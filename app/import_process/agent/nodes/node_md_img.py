import base64
import re
from collections import deque
from pathlib import Path
from typing import Tuple, List, Dict

from langchain_core.messages import HumanMessage
from urllib.parse import quote

from app.clients.minio_utils import get_minio_client
from app.conf.lm_config import lm_config
from app.conf.minio_config import minio_config
from app.core.load_prompt import load_prompt
from app.core.logger import logger
from app.import_process.agent.node_base import NodeBase
from app.import_process.agent.state import ImportState, create_import_state
from app.lm.lm_utils import get_llm_client
from app.utils.rate_limit_utils import apply_api_rate_limit
from app.utils.task_utils import TaskCancelledError, is_task_cancelled


class NodeMdImg(NodeBase):
    """
    节点: 图片处理 (node_md_img)
    为什么叫这个名字: 处理 Markdown 中的图片资源 (Image)。
    未来要实现:
    1. 扫描 Markdown 中的图片链接。
    2. 将图片上传到 MinIO 对象存储。
    3. (可选) 调用多模态模型生成图片描述。
    4. 替换 Markdown 中的图片链接为 MinIO URL。
    """

    # 覆盖基类的 name 属性，标识节点名称
    name: str = "node_md_img"

    def process(self, state: ImportState) -> ImportState:
        """
        MD文件图片处理核心节点
        核心流程：
        1. 获取MD内容、文件路径、图片文件夹路径
        2. 扫描图片文件夹，筛选MD中实际引用的支持格式图片
        3. 调用多模态大模型为图片生成内容摘要
        4. 将图片上传至MinIO，替换MD中本地图片路径为MinIO访问URL，并填充图片摘要
        5. 备份原MD文件，保存处理后的新MD文件并更新状态

        必要参数：task_id、md_path、md_content
        更新参数：md_path、md_content

        :param state: 工作流状态对象
        :return: 更新后的状态对象
        """

        # 1. 参数准备：MD内容、MD文件路径、imgs文件夹路径
        md_content, md_path_obj, imgs_dir_obj = self._step01_check_params(state)
        # 没有images文件夹，跳过该节点
        if not imgs_dir_obj.exists():
            logger.info(f"在MD文件同级目录下无images目录，跳过图片处理节点")
            return state

        # 2. 筛选imgs文件夹中被MD文件引用了的图片及其上下文
        img_obj_list = self._step02_filter_images(md_content, imgs_dir_obj)
        # 若待处理图片列表为空，跳过该节点（入参直接就是MD文件时可能会出现该情况）
        if not img_obj_list:
            logger.info("images文件夹中没有需要处理的图片，跳过该处理节点")
            return state

        # 3. 调用VLM生成图片摘要
        summaries = self._step03_generate_summaries(
            state["task_id"], md_path_obj.stem, img_obj_list, 5, 10
        )

        # 4. 上传图片到MinIO，实现存算分离
        urls = self._step04_upload_to_minio(state["task_id"], md_path_obj.stem, img_obj_list)

        # 5. 将图片摘要和图片URL替换到MD文档
        md_content = self._step05_replace_md(md_content, summaries, urls)

        # 6. 备份并保存替换后的MD文件
        new_md_path_obj = self._step06_backup_and_save_md(md_path_obj, md_content)

        # 7. 更新state状态
        state["md_content"] = md_content
        state["md_path"] = str(new_md_path_obj)

        return state

    def _step01_check_params(self, state: ImportState) -> Tuple[str, Path, Path]:
        """从全局状态中提取并初始化MD处理所需核心数据"""

        logger.info("1. 参数准备：MD内容、MD文件路径、imgs文件夹路径")

        # （1）md_path数据处理
        md_path_obj = Path(state["md_path"])
        if not md_path_obj.exists():
            raise ValueError(f"MD文件不存在：{md_path_obj}")

        # （2）md_content数据处理
        md_content = state["md_content"]
        # 入参直接就是MD文件时会出现该情况
        if not md_content:
            md_content = md_path_obj.read_text(encoding="utf-8")
            state["md_content"] = md_content
            logger.info(f"MD内容缺失，现已重新提取：md_content = {md_content[:50]}...")

        # （3）images文件夹数据处理
        imgs_dir_obj = md_path_obj.parent / "images"

        logger.info(
            f"参数准备完成：md_content = {md_content[:50]}..., md_path_obj = {md_path_obj}, imgs_dir_obj = {imgs_dir_obj}")
        return md_content, md_path_obj, imgs_dir_obj

    def _step02_filter_images(self, md_content: str, imgs_dir_obj: Path) -> List[Tuple[str, Path, Tuple[str, str]]]:
        """
        扫描图片文件夹，过滤出「支持格式 + MD中实际引用」的图片，组装处理元数据
        :param md_content: MD文件完整内容
        :param imgs_dir_obj: 图片文件夹路径对象
        :return: 待处理图片列表，每个元素为(图片文件名, 图片完整路径, 图片上下文)元组
        """

        logger.info("2. 筛选imgs文件夹中被MD文件引用了的图片及其上下文")
        img_obj_list = []

        # 遍历images文件夹
        for img_obj in imgs_dir_obj.iterdir():
            # 如果images文件夹中的文件后缀名不支持存储到MinIO中，跳过该文件
            if (not img_obj.is_file()) or (img_obj.suffix.lower() not in minio_config.image_extensions):
                logger.warning(f"{img_obj.name}文件不符合要求，不进行处理")
                continue

            # 查询该图片在MD内容中是否被引用，若引用了同时取出其上下文内容
            context = self._get_img_context_from_md(md_content, img_obj.name, 50)
            if context is None:
                logger.warning(f"{img_obj.name}图片未被MD文件引用，不进行处理")
                continue

            img_obj_list.append((img_obj.name, img_obj, context))
            logger.info(f"{img_obj.name}图片符合要求，已加入待处理图片列表")

        logger.info(f"图片过滤完成，共{len(img_obj_list)}张图片加入待处理图片列表")
        return img_obj_list

    def _get_img_context_from_md(self, md_content: str, img_name: str, max_context: int) -> Tuple[str, str] | None:
        """
        在MD文件中查找图片在MD中的上下文
        :param md_content: MD文件内容
        :param img_name: 含后缀的图片文件名
        :param max_context: 上文或下文要获取的最大字符数
        :return: 图片上下文元组，包含图片在MD中的上下文；图片没有引用则返回None
        """

        # 定义正则表达式：查找 ![alt](images/img_name.jpg)
        # r：避免字符串转义；re.escape()：避免正则表达式转义
        pattern = re.compile(r"!\[.*?\]\(.*?" + re.escape(img_name) + r".*?\)")
        match = pattern.search(md_content)
        if not match:
            return None
        # 在MD内容中匹配到了该图片，同时把起始位置和结束位置拿出来
        start, end = match.span()

        # 提取该图片的上下文内容（考虑开头和结尾两种极端情况）
        pre_context = md_content[max(0, start - max_context): start]
        post_context = md_content[end: min(len(md_content), end + max_context)]
        return pre_context, post_context

    def _step03_generate_summaries(self, task_id: str, md_stem: str,
                                   img_obj_list: List[Tuple[str, Path, Tuple[str, str]]],
                                   max_requests: int, window_seconds: int) -> Dict[str, str]:
        """
        步骤3：批量为待处理图片生成内容摘要，带API速率限制防止触发大模型限流
        :param task_id: 任务ID，用于检查用户是否手动停止
        :param md_stem: MD文件名（不含后缀），作为大模型prompt上下文
        :param img_obj_list: 待处理图片列表，元素为(图片文件名, 图片完整路径, 图片上下文)
        :param max_requests: 每分钟最大API请求数，默认9次（按大模型限制调整）
        :param window_seconds: 速率限制滑动窗口时长，默认60秒（1分钟）
        :return: 图片摘要字典，键：图片文件名，值：图片内容摘要
        """

        logger.info("3. 调用VLM生成图片摘要")
        summaries = {}

        # 外部初始化双端队列，用于API速率限制，跨循环复用
        request_deque = deque()
        # 循环遍历每一张待处理图片
        for img_name, img_path_obj, img_context in img_obj_list:
            # 每张图开始前检查一次，用户停止后可尽快退出
            if is_task_cancelled(task_id):
                raise TaskCancelledError(f"任务 {task_id} 已被用户手动停止")

            logger.info(f"正在为【{img_name}】图片生成摘要...")
            try:
                # （1）VLM速率限制（避免因为频繁调用而触发大模型风控）
                apply_api_rate_limit(request_deque, max_requests=max_requests, window_seconds=window_seconds)

                # （2）生成提示词模版
                prompt = load_prompt(
                    name="image_summary",
                    md_stem=md_stem,
                    img_context=img_context
                )

                # （3）调用VLM生成图片摘要（设置超时，避免单张图片无限阻塞）
                vlm = get_llm_client(
                    model=lm_config.vlm_model,
                    timeout=120,
                    max_retries=1,
                )
                # 将图片进行base64编码，可以直接用于网络传输
                img_base64c = base64.b64encode(img_path_obj.read_bytes()).decode("utf-8")
                resp = vlm.invoke(input=[HumanMessage(
                    content=[
                        {
                            "type": "text",
                            "text": prompt
                        },
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:image/jpeg;base64,{img_base64c}",
                                "detail": "high"
                            }
                        }
                    ]
                )])
                # 对响应数据进行格式调整并存入字典
                alt = resp.content.strip().replace("\n", "")
                summaries[img_name] = alt
                logger.info(f"{img_name}图片的摘要已生成：{alt}")
            except Exception as e:
                logger.warning(f"【{img_name}】生成摘要失败，但不影响节点运行，错误信息如下：\n{str(e)}")

        logger.info(f"所有图片的摘要都已生成，共{len(summaries)}份")
        return summaries

    def _step04_upload_to_minio(self, task_id: str, md_stem: str,
                                img_obj_list: List[Tuple[str, Path, Tuple[str, str]]]) -> Dict[str, str]:
        """
        清理MinIO上的旧目录 -> 上传图片到MinIO
        :param task_id: 任务ID，用于检查用户是否手动停止
        :param md_stem: MD文件名（不含后缀），作为MinIO中的部分存储路径标识，标识该路径下的图片都是该MD文档中的图片
        :param img_obj_list: 待处理图片列表，元素为(图片文件名, 图片完整路径, 图片上下文)
        :return: 图片URL字典，键：图片文件名，值：图片URL
        """

        logger.info("4. 上传图片到MinIO，实现存算分离")

        # （1）参数准备：MinIO客户端、MinIO存储目录
        logger.info("（1）参数准备：MinIO客户端、MinIO存储目录")
        minio_client = get_minio_client()
        upload_dir = f"{minio_config.minio_img_dir}/{task_id}/{md_stem}".replace(" ", "_")
        logger.info(f"MinIO客户端创建完成，桶为{minio_config.bucket_name}，存储目录为{upload_dir}")

        # 按任务隔离图片目录，保留其他文档的图片。

        # （3）开始上传
        logger.info("（3）开始上传")
        urls = {}

        for img_name, img_obj, _ in img_obj_list:
            if is_task_cancelled(task_id):
                raise TaskCancelledError(f"任务 {task_id} 已被用户手动停止")
            minio_client.fput_object(
                bucket_name=minio_config.bucket_name,
                object_name=f"{upload_dir}/{img_name}",
                file_path=img_obj,
                content_type=f"image/{img_name.split('.')[-1]}"
            )
            # 示例：http://192.168.200.100:9000/knowledge-db-files/upload-images/hak180%E4%BA%A7%E5%93%81%E5%AE%89%E5%85%A8%E6%89%8B%E5%86%8C/4e6c79160aa0edb9873bb4cd722f511d5b6850712754e457edc9716f2f509736.jpg
            url = f"http://127.0.0.1:8001/objects/{quote(f'{upload_dir}/{img_name}', safe='/')}"
            urls[img_name] = url
            logger.info(f"{img_name}上传成功：{url}")

        logger.info(f"所有图片已上传完成，共{len(urls)}个")
        return urls

    def _step05_replace_md(self, md_content: str, summaries: Dict[str, str], urls: Dict[str, str]) -> str:
        """
        替换MD文件中的图片摘要和URL
        :param md_content: MD文件内容
        :param summaries: 图片摘要字典，键：图片文件名，值：图片内容摘要
        :param urls: 图片URL字典，键：图片文件名，值：图片URL
        :return: 替换后的MD文件内容
        """

        logger.info("5. 将图片摘要和图片URL替换到MD文档")
        # （1）合并图片摘要和URL，键：图片文件名，值：元组 (图片摘要, URL)
        logger.info("（1）合并图片摘要和URL")
        merged_dict = {
            img_name: (summary, url) for img_name, summary in summaries.items() if (url := urls.get(img_name))
        }
        logger.info(f"合并完成，共{len(merged_dict)}份待替换的图片信息")

        # （2）开始替换
        logger.info("（2）开始替换")
        for img_name, (summary, url) in merged_dict.items():
            # 通过正则匹配替换
            # 示例：![](images/4e6c79160aa0edb9873bb4cd722f511d5b6850712754e457edc9716f2f509736.jpg)
            pattern = re.compile(r"!\[.*?\]\(.*?" + re.escape(img_name) + r".*?\)")
            md_content = pattern.sub(f"![{summary}]({url})", md_content)

        logger.info(f"所有图片已替换完成，共{len(merged_dict)}份")
        return md_content

    def _step06_backup_and_save_md(self, md_path_obj: Path, md_content: str) -> Path:
        """
        备份并保存替换后的MD文件
        :param md_path_obj: 旧MD文件路径对象
        :param md_content: 替换后的MD文件内容
        :return: 替换后的新MD文件路径
        """

        logger.info("6. 备份并保存替换后的MD文件")
        new_md_path_obj = md_path_obj.with_name(md_path_obj.name.replace(".md", "_new.md"))
        with open(new_md_path_obj, "w", encoding="utf-8") as f:
            f.write(md_content)
        logger.info(f"已保存替换后的MD文件：{new_md_path_obj}")
        return new_md_path_obj
