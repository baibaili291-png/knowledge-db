import os.path

from app.core.logger import logger
from app.import_process.agent.node_base import NodeBase
from app.import_process.agent.state import ImportState, create_import_state


class NodeEntry(NodeBase):
    """
    节点: 入口节点 (EntryNode)
    为什么叫这个名字: 作为图的 Entry Point，负责接收外部输入并决定流程走向。
    功能:
    1. 接收文件路径。
    2. 判断文件类型 (PDF / Word / MD)。
    3. 设置 state 中的路由标记 (is_pdf_read_enabled / is_md_read_enabled)。

    说明：
    - PDF、DOC、DOCX 统一走 MinerU 解析，复用 node_pdf_to_md；
    - MD 直接进入后续图片处理流程。
    """

    # 覆盖基类的 name 属性，标识节点名称
    name: str = "node_entry"

    def process(self, state: ImportState) -> ImportState:
        """
        节点入参：
        - 必须包含 task_id(任务ID)
        - local_file_path(原始文件路径)
        - local_dir(输出文件的放置路径)
        节点出参：
        - is_pdf_read_enabled/is_md_read_enabled
        - pdf_path/md_path
        - file_title

        :param state: 工作流状态对象(包含入参的设置)
        :return: 更新后的状态对象(出参发生了改变)
        """

        # 1. 参数校验
        logger.info("1. 入参校验")
        if not state["task_id"]:
            raise ValueError("核心参数缺失：task_id")
        elif not state["local_file_path"]:
            raise ValueError("核心参数缺失：local_file_path")
        elif not state["local_dir"]:
            raise ValueError("核心参数缺失：local_dir")
        else:
            logger.info("入参校验通过")

        # 2. 根据文件后缀判断文件类型，设置对应状态
        logger.info("2. 判断文件类型")
        # 去除路径首尾的空白字符，并统一转小写，兼容 .PDF / .DOCX
        file_path = state["local_file_path"].strip()
        lower_path = file_path.lower()

        if lower_path.endswith((".pdf", ".doc", ".docx")):
            # MinerU 支持 PDF / Word 等格式，统一复用现有的 MinerU 解析节点
            logger.info(f"MinerU 解析文件：{file_path}")
            state["is_pdf_read_enabled"] = True
            state["pdf_path"] = file_path
        elif lower_path.endswith(".md"):
            logger.info(f"MD文件：{file_path}")
            state["is_md_read_enabled"] = True
            state["md_path"] = file_path
        else:
            raise ValueError(
                f"不支持的文件类型：{file_path}；"
                f"当前支持 .pdf / .doc / .docx / .md"
            )

        # 3. 从文件路径获取去后缀的文件名
        logger.info("3. 从文件路径获取去后缀的文件名")
        file_name = os.path.basename(file_path)
        file_title = os.path.splitext(file_name)[0]
        state["file_title"] = file_title
        logger.info(f"去后缀的文件名：{file_title}")

        return state
