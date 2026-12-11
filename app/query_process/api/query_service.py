import uuid

import uvicorn
from fastapi import FastAPI, HTTPException, Request, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse, Response
from app.clients.minio_utils import get_minio_client
from app.conf.minio_config import minio_config
from pydantic import BaseModel, Field

from app.clients.mongo_history_utils import clear_history, get_recent_messages
from app.core.logger import PROJECT_ROOT, logger
from app.query_process.agent.main_graph import QueryWorkflow
from app.query_process.agent.state import create_query_state
from app.utils.sse_utils import sse_generator, push_to_session, SSEEvent, create_sse_queue
from app.utils.task_utils import update_task_status, TASK_STATUS_COMPLETED, TASK_STATUS_FAILED, TASK_STATUS_PROCESSING, \
    get_task_result, get_done_task_list, get_task_status, mark_task_failed, task_push_queue

# 定义fastapi对象
app = FastAPI(
    title="knowledge database query service",
    description="智能知识库查询服务",
    version="0.1.0"
)
# 跨域
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://127.0.0.1:8000", "http://localhost:8000", "http://127.0.0.1:8001", "http://localhost:8001"],  # 允许所有前端域名访问（生产环境建议指定具体域名）
    allow_credentials=True,  # 允许携带Cookie等认证信息
    allow_methods=["*"],  # 允许所有HTTP方法（GET/POST/PUT/DELETE等）
    allow_headers=["*"],  # 允许所有请求头
)


# --------------------------
# 核心接口：页面访问接口
# 返回前端聊天界面
# --------------------------
@app.get("/query.html", response_class=FileResponse)
async def get_query_page():
    # 拼接HTML文件绝对路径，基于项目根目录定位
    query_page_path = PROJECT_ROOT / "app" / "query_process" / "page" / "query.html"
    logger.info(f"智能知识库查询系统前端页面绝对路径：{query_page_path}")

    if not query_page_path.exists():
        msg = f"智能知识库查询系统前端页面不存在：{query_page_path}"
        logger.exception(msg)
        raise HTTPException(status_code=404, detail=msg)

    return FileResponse(
        query_page_path,
        media_type="text/html"
    )


# 定义接口接收的数据结构
@app.get("/objects/{object_name:path}")
def get_private_object(object_name: str):
    if not object_name.startswith(f"{minio_config.minio_img_dir}/"):
        raise HTTPException(status_code=404, detail="File not found")
    client = get_minio_client()
    if client is None:
        raise HTTPException(status_code=503, detail="Storage unavailable")
    response = None
    try:
        response = client.get_object(minio_config.bucket_name, object_name)
        return Response(content=response.read(), media_type=response.headers.get("Content-Type", "application/octet-stream"))
    except Exception:
        raise HTTPException(status_code=404, detail="File not found")
    finally:
        if response is not None:
            response.close()
            response.release_conn()


class QueryRequest(BaseModel):
    """查询请求数据结构"""
    # session_id可选，未传则后台自动生成
    session_id: str = Field(None, description="会话ID")
    # ...必须填写
    query: str = Field(..., description="查询内容")
    is_stream: bool = Field(False, description="是否流式返回")
    web_only: bool = Field(False, description="联网问答模式：跳过商品确认，直接联网搜索回答")


# --------------------------
# 核心接口：检索查询接口
# 接收用户提问并启动后台处理图逻辑
# --------------------------
@app.post("/query")
async def query(request: QueryRequest, background_tasks: BackgroundTasks):
    """
    1. 解析参数
    2. 更新任务状态
    3. 调用处理流程图
    4. 返回结果
    :param request:
    :param background_tasks:
    :return:
    """
    # 若前端未指定session_id，则用uuid生成一个
    session_id = request.session_id if request.session_id else str(uuid.uuid4())
    user_query = request.query
    is_stream = request.is_stream

    if is_stream:
        # 如果需要流式输出，则创建一个sse队列
        create_sse_queue(session_id)
        # 启动后台处理流程
        background_tasks.add_task(run_query_graph, session_id, user_query, is_stream, request.web_only)
        return {
            "session_id": session_id,
            "message": "结果正在处理中..."
        }
    else:
        # 如果不需要流式输出，则直接调用处理流程图
        run_query_graph(session_id, user_query, is_stream, request.web_only)
        if get_task_status(session_id) == TASK_STATUS_FAILED:
            raise HTTPException(status_code=500, detail="Query failed; see server logs")
        return {
            "session_id": session_id,
            "message": "结果处理完成",
            "answer": get_task_result(session_id, "answer", ""),
            # TODO: 为什么这个是空
            "done_list": get_done_task_list(session_id)
        }


# 定义查询接口
def run_query_graph(session_id: str, user_query: str, is_stream: bool = True, web_only: bool = False):
    # （1）更新任务全局状态为：处理中
    update_task_status(session_id, TASK_STATUS_PROCESSING, is_stream)

    # （2）定义初始state
    state = create_query_state(
        session_id=session_id,
        original_query=user_query,
        is_stream=is_stream,
        web_only=web_only
    )

    try:
        # （3）启动全流程
        QueryWorkflow.create_and_run(state, is_stream)
        # （4）全流程结束后更新任务状态
        update_task_status(session_id, TASK_STATUS_COMPLETED, is_stream)
    except Exception as e:
        logger.exception("查询流程执行失败")
        message = "查询处理失败，请稍后重试；如果持续出现，请查看服务日志。"
        mark_task_failed(session_id, message)
        if is_stream:
            task_push_queue(session_id)
        # 如果是流式输出，则手动推送一个错误的消息
        if is_stream:
            push_to_session(session_id, SSEEvent.ERROR, {"error": message})


# --------------------------
# 核心接口：流式获取接口 (SSE)
# 建立 SSE 长连接，实时推送任务进度与生成文本
# --------------------------
@app.get("/stream/{session_id}")
async def stream(session_id: str, request: Request):
    """
    sse 实时返回结果
    """
    return StreamingResponse(
        sse_generator(session_id, request),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no"
        }
    )


# --------------------------
# 核心接口：会话历史查询
# 从MongoDB中获取当前会话的历史聊天记录
# --------------------------
@app.get("/history/{session_id}")
async def get_history(session_id: str, limit: int = 50):
    """
    查询当前会话历史记录
    """
    try:
        recent_messages = get_recent_messages(session_id, limit)
        return {"session_id": session_id, "items": recent_messages}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"history error: {e}")


# --------------------------
# 核心接口：清空会话历史
# 删除MongoDB中该会话的所有记录
# --------------------------
@app.delete("/history/{session_id}")
async def clear_chat_history(session_id: str):
    """
    清空指定会话的历史记录
    """
    count = clear_history(session_id)
    return {"message": "历史会话已清空", "deleted_count": count}


# --------------------------
# 核心接口：健康检查接口
# 返回前端聊天界面
# --------------------------
@app.get("/health")
async def health():
    """
    检查服务是否正常
    """
    return {"ok": True}


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8001)
