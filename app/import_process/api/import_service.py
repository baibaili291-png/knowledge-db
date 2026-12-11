import os
import shutil
import uuid
from datetime import datetime
from pathlib import Path
from typing import Dict, Any

import uvicorn
# 第三方库
from fastapi import FastAPI, UploadFile, File, BackgroundTasks, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse

# 项目内部工具/配置/客户端
from app.clients.minio_utils import get_minio_client
from app.conf.minio_config import minio_config
from app.core.logger import logger
from app.import_process.agent.main_graph import ImportWorkflow
from app.import_process.agent.state import create_import_state
from app.utils.path_util import PROJECT_ROOT
from app.utils.task_utils import (
    add_running_task,
    add_done_task,
    get_done_task_list,
    get_running_task_list,
    update_task_status,
    get_task_status,
    get_task_result,
    mark_task_failed,
    get_failed_task_list,
    cancel_task,
    is_task_cancelled,
    TaskCancelledError,
    TASK_STATUS_PROCESSING, TASK_STATUS_COMPLETED, TASK_STATUS_FAILED,
    TASK_STATUS_CANCELLED,
)

# 初始化FastAPI应用实例
# 标题和描述会在Swagger文档(http://ip:port/docs)中展示
app = FastAPI(
    title="knowledge database import service",
    description="智能知识库导入服务",
    version="0.1.0",
)

# 跨域中间件配置：解决前端调用后端接口的跨域限制
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://127.0.0.1:8000", "http://localhost:8000", "http://127.0.0.1:8001", "http://localhost:8001"],  # 允许所有前端域名访问（生产环境建议指定具体域名）
    allow_credentials=True,  # 允许携带Cookie等认证信息
    allow_methods=["*"],  # 允许所有HTTP方法（GET/POST/PUT/DELETE等）
    allow_headers=["*"],  # 允许所有请求头
)


# --------------------------
# 静态页面路由：返回智能知识库导入系统的前端页面import.html
# 访问地址：http://localhost:8000/import
# --------------------------
@app.get("/import.html", response_class=FileResponse)
async def get_import_page():
    """返回文件导入前端页面：import.html"""

    # 拼接HTML文件绝对路径，基于项目根目录定位
    import_page_path = PROJECT_ROOT / "app" / "import_process" / "page" / "import.html"
    # 日志记录页面访问的文件路径，方便排查文件不存在问题
    logger.info(f"智能知识库导入系统前端页面绝对路径：{import_page_path}")

    # 校验文件是否存在，不存在则抛出404异常
    if not import_page_path.exists():
        msg = f"智能知识库导入系统前端页面不存在：{import_page_path}"
        logger.exception(msg)
        raise HTTPException(status_code=404, detail=msg)

    # 以FileResponse返回HTML文件，浏览器自动渲染
    return FileResponse(
        path=import_page_path,
        media_type="text/html",  # 显式指定媒体类型为HTML，确保浏览器正确解析
    )


# --------------------------
# 核心接口：文件上传接口
# 支持多文件上传，核心流程：接收文件 → 本地保存 → MinIO上传 → 启动后台任务
# 访问地址：http://localhost:8000/upload （POST请求，form-data格式传参）
# --------------------------
@app.post("/upload", summary="文件上传接口", description="支持多文件批量上传，自动触发知识库导入全流程")
async def upload_files(background_tasks: BackgroundTasks, files: list[UploadFile] = File(...)):
    """
    文件上传核心接口
    1. 接收前端上传的多文件（PDF/DOC/DOCX/MD）
    2. 按「日期/任务ID」分层保存到本地输出目录，避免文件冲突
    3. 将文件上传至MinIO对象存储，做持久化保存
    4. 为每个文件生成唯一TaskID，启动独立的LangGraph后台处理任务
    5. 实时更新任务状态，供前端轮询监控进度
    :param background_tasks: FastAPI后台任务对象，用于异步执行LangGraph流程
    :param files: 前端上传的文件列表（form-data格式）
    :return: 包含上传结果和所有任务ID的JSON响应
    """

    logger.info(f"{'*' * 20}【文件上传接口】开始执行{'*' * 20}")
    # 任务id列表
    task_ids = []

    # 遍历上传的所有文件，分别实现文件存储和启动异步任务
    for file in files:
        file_name = Path((file.filename or "").replace("\\", "/")).name
        if file_name in ("", ".", ".."):
            raise HTTPException(status_code=400, detail="Invalid filename")

        # （1）为每个文件生成一个唯一的任务id
        task_id = str(uuid.uuid4())
        task_ids.append(task_id)
        logger.info(f"（1）已为【{file_name}】文件生成任务ID：{task_id}")

        # 任务追踪开始：标记「文件上传接口」为「运行中」，前端轮询可查
        add_running_task(task_id, "upload_files")

        # （2）构建该任务中产物的存储路径（.../年月日/任务ID/）
        task_output_path = PROJECT_ROOT / "other" / datetime.now().strftime("%Y%m%d") / task_id
        # 目录不存在则创建，存在则不做处理
        os.makedirs(task_output_path, exist_ok=True)
        logger.info(f"（2）已为【{file_name}】文件构建产物输出路径：{task_output_path}")

        # （3）将所有前端文件存储到本地指定目录（用于后续MinIO上传）
        # 构建文件保存路径
        file_path = task_output_path / file_name
        with open(file_path, "wb") as file_buffer:
            # 将FastAPI接收到的文件的二进制内容复制到一个内存缓冲区中
            shutil.copyfileobj(file.file, file_buffer)
        logger.info(f"（3）已将【{file_name}】文件保存至本地：{file_path}")

        # （4）将本地存储着的该文件上传至MinIO
        try:
            # 准备MinIO参数
            bucket_name = minio_config.bucket_name
            object_name = f"{minio_config.minio_file_dir}/{datetime.now().strftime('%Y%m%d')}/{task_id}/{file_name}".replace(
                " ", "_")

            client = get_minio_client()
            # 上传至MinIO
            client.fput_object(
                bucket_name=bucket_name,
                object_name=object_name,
                file_path=file_path,
                content_type=file.content_type
            )
            logger.info(f"（4）已将【{file_name}】文件已上传至MinIO")
        except Exception as e:
            logger.warning(f"（4）【{file_name}】文件上传MinIO失败，但不影响任务执行，错误信息如下：\n{str(e)}")

        # （5）启动后台任务
        logger.info(f"（5）准备启动后台任务【{task_id}】")
        background_tasks.add_task(run_graph_task, task_id, task_output_path, file_path)
        logger.info(f"后台任务【{task_id}】已启动")

        # 任务追踪结束：标记「文件上传接口」为「已完成」，前端轮询可查
        add_done_task(task_id, "upload_files")

    logger.info(f"{'*' * 20}【文件上传接口】执行完成，已启动{len(task_ids)}个任务{'*' * 20}")
    return {
        "code": 200,
        "message": "",
        "task_ids": task_ids
    }


# --------------------------
# 后台任务：LangGraph全流程执行
# 独立于主请求线程，由BackgroundTasks触发，避免阻塞接口响应
# --------------------------
def run_graph_task(task_id: str, local_dir: Path, local_file_path: Path):
    """
    LangGraph全流程执行后台任务
    核心流程：初始化状态 → 流式执行图节点 → 实时更新任务状态 → 异常捕获
    任务状态更新：pending → processing → completed/failed/cancelled
    节点进度更新：每完成一个节点，将节点名加入done_list，供前端轮询查看
    :param task_id: 全局唯一任务ID，关联单个文件的全流程处理
    :param local_dir: 该任务的本地文件存储目录（含临时文件/解析结果）
    :param local_file_path: 上传文件的本地绝对路径
    """
    try:
        # 任务在后台真正开始前可能已被用户点击停止
        if is_task_cancelled(task_id):
            update_task_status(task_id, TASK_STATUS_CANCELLED)
            logger.info(f"[{task_id}] 任务已提前停止，跳过执行")
            return

        # （1）更新任务全局状态为：处理中
        update_task_status(task_id, TASK_STATUS_PROCESSING)

        # （2）初始化state
        state = create_import_state(
            task_id=task_id,
            local_dir=str(local_dir),
            local_file_path=str(local_file_path)
        )

        # （3）流式执行LangGraph全流程（stream模式：实时获取每个节点的执行结果）
        for event in ImportWorkflow.create_and_run(state, stream=True):
            for node_name, node_result in event.items():
                # 记录每个节点完成的日志，包含任务ID和节点名，方便追踪执行顺序
                logger.info(f"【{task_id}】LangGraph节点执行完成：{node_name}")
                # 将完成的节点名加入【已完成列表】，前端轮询/status/{task_id}可实时获取
                # add_done_task(task_id, node_name)

        # （4）全流程执行完成；如果期间用户点了停止，状态保持 cancelled
        if is_task_cancelled(task_id):
            update_task_status(task_id, TASK_STATUS_CANCELLED)
            logger.info(f"[{task_id}] LangGraph执行结束，任务已被手动停止")
        else:
            update_task_status(task_id, TASK_STATUS_COMPLETED)
            logger.info(f"[{task_id}] LangGraph全流程执行完毕，任务完成")
    except TaskCancelledError:
        update_task_status(task_id, TASK_STATUS_CANCELLED)
        logger.info(f"[{task_id}] 任务已被用户手动停止")
    except Exception as e:
        # 捕获全流程异常；如果已手动停止，不要覆盖为 failed
        if is_task_cancelled(task_id):
            update_task_status(task_id, TASK_STATUS_CANCELLED)
            logger.info(f"[{task_id}] 任务在失败前已被手动停止")
        else:
            logger.exception(f"【{task_id}】LangGraph全流程执行失败，异常信息如下：\n{str(e)}")
            failed_steps = get_running_task_list(task_id)
            if "文档转Markdown" in failed_steps:
                message = "文档转换失败：请检查文件是否损坏、加密或为扫描件；必要时检查 MinerU 配置。"
            else:
                message = "处理失败，请检查服务日志或稍后重试。"
            mark_task_failed(task_id, message)


# --------------------------
# 手动停止任务接口
# --------------------------
@app.post("/stop/{task_id}", summary="手动停止任务", description="标记任务为已停止，并让工作流在下一个节点/检查点退出")
def stop_task(task_id: str):
    """
    手动停止指定任务。

    说明：
    - 会立即把任务状态置为 cancelled，前端轮询会停止；
    - 正在执行的节点会在下一次取消检查时退出；
    - 正在阻塞的外部 API 请求需要等其返回或超时后才能退出线程。
    """
    status = cancel_task(task_id)
    logger.info(f"【{task_id}】收到手动停止请求，当前状态：{status}")
    return {
        "code": 200,
        "task_id": task_id,
        "status": status,
    }


# --------------------------
# 核心接口：任务状态查询接口
# 前端轮询此接口获取单个任务的处理进度和状态
# 访问地址：http://localhost:8000/status/{task_id} （GET请求）
# --------------------------
@app.get("/status/{task_id}", summary="任务状态查询接口", description="根据task_id查询单个文件的处理进度和全局状态")
def get_task_progress(task_id: str):
    """
    任务状态查询接口
    前端轮询此接口（如每秒1次），获取任务的实时处理进度
    返回数据均来自内存中的任务管理字典（task_utils.py），高性能无IO
    :param task_id: 全局唯一任务ID（由/upload接口返回）
    :return: 包含任务全局状态、已完成节点、运行中节点的JSON响应
    """

    # 构造任务状态返回体
    task_status_info: Dict[str, Any] = {
        "code": 200,
        "task_id": task_id,
        "status": get_task_status(task_id),  # 任务全局状态：pending/processing/completed/failed/cancelled
        "done_list": get_done_task_list(task_id),  # 已完成的节点/阶段列表
        "running_list": get_running_task_list(task_id),  # 正在运行的节点/阶段列表
        "failed_list": get_failed_task_list(task_id),
        "error": get_task_result(task_id, "error"),
    }
    # 记录状态查询日志，方便追踪前端轮询情况
    logger.info(f"【{task_id}】任务状态查询，当前状态：{task_status_info['status']}，已完成节点：{task_status_info['done_list']}")
    return task_status_info


# --------------------------
# 服务启动入口
# 直接运行此脚本即可启动FastAPI服务，无需额外执行uvicorn命令
# --------------------------
if __name__ == '__main__':
    # 启动uvicorn服务，绑定本地IP和8000端口，关闭自动重载（生产环境建议用workers多进程）
    # host：127.0.0.1仅本地访问，生产环境改为0.0.0.0后允许所有IP访问
    uvicorn.run(app, host="0.0.0.0", port=8000)
