import json
import re
from pathlib import Path
from typing import List, Dict, Tuple, Any

from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.core.logger import logger
from app.import_process.agent.node_base import NodeBase
from app.import_process.agent.state import ImportState

"""
chunk结构说明：
    "file_title": 去后缀的MD文件名
    "title": chunk标题（无标题时命名为【无标题】，精切后命名为原标题-部分数）
    "parent_title": 父标题（默认文件名，精切后为原标题）
    "part": 部分数（0代表没有精切，其余数字代表精切后的第几部分）
    "content": chunk内容
"""

# --- 配置参数 (Configuration) ---
# 单个Chunk最大字符长度：超过则触发二次切分（适配大模型上下文窗口）
MAX_CHUNK_LENGTH = 700
# 短Chunk合并阈值：同父标题的短Chunk会被合并，减少碎片化
MIN_CHUNK_LENGTH = 500


class NodeDocumentSplit(NodeBase):
    """
    节点: 文档切分 (node_document_split)
    为什么叫这个名字: 将长文档切分成小的 Chunks (切片) 以便检索。
    未来要实现:
    1. 基于 Markdown 标题层级进行递归切分。
    2. 对过长的段落进行二次切分。
    3. 生成包含 Metadata (标题路径) 的 Chunk 列表。
    """

    # 覆盖基类的 name 属性，标识节点名称
    name: str = "node_document_split"

    def process(self, state: ImportState) -> ImportState:
        """
        节点：文档切分（node_document_split）
        整体流程：加载输入 → 按MD标题初切 → 长切短合 → 统计输出 → 结果备份
        核心目的：将长MD文档切分为长度适中的Chunk，适配大模型上下文窗口和向量检索
        后续扩展点：可在各步骤间新增Chunk元信息补充、自定义切分规则、向量入库前置处理等

        必要参数：task_id、md_path、md_content、file_title
        更新参数：chunks

        :param state: 工作流状态对象
        :return: 更新后的状态对象
        """

        # 1. 入参校验
        md_path, md_content, file_title = self._step01_check_params(state)

        # 2. 初切：按标题切分
        chunks = self._step02_split_by_titles(md_content, file_title)

        # 3. 精切：长切短合
        chunks = self._step03_split_by_length(chunks)

        # 4. chunks备份至本地和state更新
        self._step04_backup_chunks(md_path, chunks)
        state["chunks"] = chunks

        return state

    def _step01_check_params(self, state: ImportState) -> Tuple[Path, str, str]:
        """
        入参校验
        :param state: 工作流状态对象
        """

        logger.info("1. 入参校验")

        # （1）task_id校验
        task_id = state.get("task_id") or ""
        if not task_id:
            raise ValueError("【task_id】核心参数缺失")

        # （2）md_path校验
        md_path = state.get("md_path") or ""
        if not md_path:
            raise ValueError("【md_path】核心参数缺失")
        md_path = Path(md_path)

        # （3）md_content校验
        md_content = state.get("md_content") or ""
        if not md_content:
            logger.warning("【md_content】核心参数缺失，尝试从MD文档中读取")
            md_content = md_path.read_text(encoding="utf-8")
            if not md_content:
                raise ValueError("MD文档读取失败，【md_content】核心参数缺失")
        # 统一不同操作系统的换行符为Unix标准\n
        md_content = md_content.strip().replace("\r\n", "\n").replace("\r", "\n")

        # （4）file_title校验
        file_title = state.get("file_title") or ""
        if not file_title:
            raise ValueError("【file_title】核心参数缺失")

        logger.info("入参校验通过")
        return md_path, md_content, file_title

    def _step02_split_by_titles(self, md_content: str, file_title: str) -> List[Dict[str, Any]]:
        """
        将MD文档按\n分块 -> 遍历 -> 若是标题则存储之前的内容，反之拼接到之前的内容后面 -> 返回切分好的chunks
        :param md_content: Markdown 文档内容
        :param file_title: 文件标题（不含后缀）
        :return: 切分后的章节列表
        """

        logger.info("2. 初切：按标题切分")
        chunks = []

        # 当前标题
        chunk_title = ""
        # chunk内容缓存区
        chunk_lines = []

        def _flush_chunk():
            """内部辅助函数：将当前缓存的标题及其内容放入chunks列表"""
            # 针对第一个标题所做的处理
            if not chunk_lines:
                return
            # 将当前标题及其内容封装后放入chunks中
            chunk = {
                # 文件标题（不含后缀）
                "file_title": file_title,
                # 该内容部分的标题，初切中是原标题，精切后是原标题+第几部分
                "title": chunk_title,
                # 该内容部分的父标题，初切中为文件标题，精切中为chunk的父标题（未精切仍未文件标题，精切后变为原标题）
                "parent_title": file_title,
                # 该内容的部分号，初切中为0（未被精切），精切中为第几部分（1、2、3...）
                "part": 0,
                # 当前标题及其内容：因为用\n做的切分，所以要将\n加回到每一行之间，拼接成一段文本
                "content": "\n".join(chunk_lines)
            }
            chunks.append(chunk)
            logger.debug(f"【第{len(chunks)}个chunk】：{chunk}")

        # 定义正则匹配标题
        title_pattern = r'\s*#{1,6}\s+.+'
        # 代码块标识符：标记当前行是否处于代码块中
        in_code_block = False
        # 将md切分成每一行，不保留\n（换段的\n\n切分后第二部分为空）
        lines = md_content.split("\n")
        # 将MD文档按行遍历
        for line in lines:
            # （1）若当前行在代码块中则直接拼接
            if line.strip().startswith("```") or line.strip().startswith("~~~"):
                in_code_block = not in_code_block
                chunk_lines.append(line)
                continue

            # （2）判断当前行是否是标题
            if not in_code_block and re.match(title_pattern, line):
                # 是则将chunk内容缓存区格式化后放入chunks列表
                _flush_chunk()
                # 记录当前chunk标题
                chunk_title = line.strip()
                # 将chunk缓存区重置为当前行即新标题，开始新的遍历
                chunk_lines = [line]
            else:
                # 不是则加入chunk内容暂存区
                chunk_lines.append(line)
        # 将最后一个标题及其内容添加到chunks列表中
        _flush_chunk()

        # 针对无标题文档进行处理：title直接是file_title
        if len(chunks) == 1 and not chunks[0].get("title"):
            chunks[0]["title"] = "无标题"
            logger.info(f"文档共有{len(lines)}行，全文无标题，将作为单个chunk处理")
            return chunks

        logger.info(f"文档共有{len(lines)}行，已全部按照标题切分完成，标题共有{len(chunks)}个")
        return chunks

    def _step03_split_by_length(self, chunks: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        通过LangChain切分器对较长和较短文本进行精细化切分
        执行流程：1.切分超长章节 2.合并过短章节 3.父标题兜底（适配Milvus向量库schema）
        :param chunks: 步骤2处理后的章节列表
        :return: 长度适中、低碎片化的最终Chunk列表
        """

        logger.info("3. 精切：长切短合")

        # （1）切分超长chunk
        split_chunks = []
        logger.info("（1）切分超长chunk")
        for chunk in chunks:
            logger.info(f"【{chunk.get('title') or ''}】切分开始")
            sub_chunks = self._split_long_chunk(chunk)
            # extend()：a列表中的元素分别添加到b列表中
            # append()：a列表整个作为一个元素添加到b列表中
            split_chunks.extend(sub_chunks)

        # （2）合并过短chunk
        merge_chunks = self._merge_short_chunk(split_chunks)

        return merge_chunks

    def _split_long_chunk(self, chunk: Dict[str, Any]) -> List[Dict[str, Any]]:
        """
        【辅助函数】超长章节二次切分（核心适配LangChain分割器）
        功能：单个章节内容超限时，按「段落→句子→空格」从粗到细切分，保留语义
        切分规则：1.先按空行(段落) 2.再按换行 3.最后按中英文标点/空格
        :param chunk: 原始章节字典，必须包含content键，可选title/file_title等
        :return: 切分后的子章节列表，每个子章节带父标题/序号等元信息
        """

        sub_chunks = []

        # （1）chunk内容未超过最大长度时，无需二次切分
        content = chunk.get("content") or ""
        if len(content) <= MAX_CHUNK_LENGTH:
            logger.debug(f"内容未超过最大长度{MAX_CHUNK_LENGTH}，无需二次切分，chunk如下：\n{chunk}")
            return [chunk]

        # （2）极端情况：标题长度超过最大长度时，无法切分
        title = chunk.get("title") or ""
        if len(title) >= MAX_CHUNK_LENGTH:
            logger.debug(f"标题超过最大长度{MAX_CHUNK_LENGTH}，无法切分，chunk如下：\n{chunk}")
            return [chunk]

        # （3）超长chunk切分
        # 初始化LangChain递归字符文本切分器（核心工具：按分隔符优先级切分，保留语义）
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=MAX_CHUNK_LENGTH,
            chunk_overlap=0,
            separators=["\n\n", "\n", "。", "！", "？", "；", ".", "!", "?", ";", " "]
        )

        for index, sub_content in enumerate(splitter.split_text(content), start=1):
            sub_chunk = chunk.copy()
            sub_chunk["title"] = (chunk.get("title") or "无标题") + "-" + str(index)
            sub_chunk["parent_title"] = chunk.get("title") or "无标题"
            sub_chunk["part"] = index
            sub_chunk["content"] = sub_content
            sub_chunks.append(sub_chunk)
            logger.debug(f"【{title}】第{index}部分：{sub_content}")

        logger.info(f"【{title}】切分完成，共{len(sub_chunks)}个部分")
        return sub_chunks

    def _merge_short_chunk(self, chunks: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        【辅助函数】过短章节合并（减少碎片化，提升检索效果）
        核心规则：仅合并「同父标题」且「当前块长度不足阈值」的相邻Chunk，避免跨章节合并
        :param chunks: 待合并的Chunk列表（通常是_split_long_chunk切分后的结果）
        :return: 合并后的Chunk列表，长度适中，保留元信息
        """

        logger.info("（2）合并过短chunk")
        merge_chunks = []

        merge_chunk = None
        for chunk in chunks:
            # （1）merge_chunk为空代表循环刚开始，将当前chunk作为正在进行第一次合并的首个chunk
            if merge_chunk is None:
                merge_chunk = chunk.copy()
                continue

            # 获取正在合并的chunk的信息
            merge_chunk_title = merge_chunk.get("title")
            merge_chunk_parent_title = merge_chunk.get("parent_title")
            merge_chunk_content = merge_chunk.get("content")

            # 获取当前chunk的信息
            chunk_parent_title = chunk.get("parent_title")
            chunk_part = chunk.get("part")
            chunk_content = chunk.get("content")

            # （2）根据条件对chunk进行合并
            # 条件1：正在合并的chunk的内容长度不足阈值
            condition1 = len(merge_chunk_content) < MIN_CHUNK_LENGTH
            # 条件2：正在合并的chunk和当前chunk是同一个父标题
            condition2 = merge_chunk_parent_title == chunk_parent_title
            if condition1 and condition2:
                merge_chunk["part"] = chunk_part
                merge_chunk["content"] += "\n\n" + chunk_content
            else:
                logger.debug(f"【{merge_chunk_title}】合并结束：{merge_chunk}")
                merge_chunks.append(merge_chunk)
                merge_chunk = chunk.copy()

        # （3）将最后一个正在进行的chunk加入结果列表
        if merge_chunk is not None:
            merge_chunk_title = merge_chunk.get("title") or ""
            logger.debug(f"【{merge_chunk_title}】合并结束：{merge_chunk}")
            merge_chunks.append(merge_chunk)

        logger.info(f"已合并为{len(merge_chunks)}个子章节")
        return merge_chunks

    def _step04_backup_chunks(self, md_path: Path, chunks: List[Dict[str, Any]]):
        """
        【步骤6】Chunk结果本地JSON备份（便于调试/问题排查，保留处理结果）
        :param state: 项目状态字典，需包含md_dir（备份目录）
        :param sections: 最终处理后的Chunk列表
        """

        logger.info("4. chunks备份至本地")
        try:
            chunks_path = md_path.parent / "chunks.json"
            chunks_path.write_text(json.dumps(chunks, ensure_ascii=False, indent=4), encoding="utf-8")
            logger.info(f"chunks结果已备份至：{str(chunks_path)}")
        except Exception as e:
            logger.exception(f"chunks结果备份失败，但不影响节点运行，错误信息如下：\n{str(e)}")
