import json
from copy import deepcopy
from pathlib import Path
from typing import List, Dict, Tuple, Any

from app.core.logger import logger
from app.import_process.agent.node_base import NodeBase
from app.import_process.agent.state import ImportState
from app.lm.embedding_utils import generate_embeddings

"""
chunk结构说明：
    "file_title": 去后缀的MD文件名
    "title": chunk标题（无标题时命名为【无标题】，精切后命名为原标题-部分数）
    "parent_title": 父标题（默认文件名，精切后为原标题）
    "part": 部分数（0代表没有精切，其余数字代表精切后的第几部分）
    "content": chunk内容
    "item_name": 商品名称
    "dense_vector": content的稠密向量
    "sparse_vector": content的稀疏向量
"""


class NodeBgeEmbedding(NodeBase):
    """
    节点: 向量化 (node_bge_embedding)
    为什么叫这个名字: 使用 BGE-M3 模型将文本转换为向量 (Embedding)。
    未来要实现:
    1. 加载 BGE-M3 模型。
    2. 对每个 Chunk 的文本进行 Dense (稠密) 和 Sparse (稀疏) 向量化。
    3. 准备好写入 Milvus 的数据格式。
    """

    # 覆盖基类的 name 属性，标识节点名称
    name: str = "node_bge_embedding"

    def process(self, state: ImportState) -> ImportState:
        """
        LangGraph核心节点：BGE-M3文本向量化处理
        主流程（串行执行，全流程异常隔离）：
            1. 入参校验：验证chunks有效性，核心数据缺失则终止当前节点
            2. chunks向量化：分批拼接文本、生成双向量，为切片绑定向量字段
            3. 状态更新：将带向量的chunks更新回全局状态，供下游Milvus入库节点使用

        必要参数：task_id、chunks
        更新参数：chunks字段新增dense_vector/sparse_vector

        :param state: 工作流状态对象
        :return: 更新后的状态对象
        """

        # 1. 入参校验
        chunks, md_path = self._step01_check_params(state)

        # 2. chunks向量化
        chunks_with_vector = self._step02_generate_vectors(chunks)

        # 3. chunks备份
        logger.info("3. chunks备份")
        try:
            chunks_path = md_path.parent / "chunks_with_vector.json"
            chunks_path.write_text(json.dumps(chunks_with_vector, ensure_ascii=False, indent=4), encoding="utf-8")
            logger.info(f"携带双向量的chunks结果已备份至：{str(chunks_path)}")
        except Exception as e:
            logger.exception(f"chunks结果备份失败，但不影响节点运行，错误信息如下：\n{str(e)}")

        # 4. 状态更新
        state["chunks"] = chunks_with_vector

        return state

    def _step01_check_params(self, state: ImportState) -> Tuple[List[Dict[str, Any]], Path]:
        """入参校验"""

        logger.info("1. 入参校验")

        # （1）chunks校验
        chunks = state.get("chunks") or []
        if not isinstance(chunks, list) or not chunks:
            raise ValueError("【chunks】核心参数缺失")

        # （2）md_path校验
        md_path = state.get("md_path") or ""
        if not md_path:
            raise ValueError("【md_path】核心参数缺失")
        md_path = Path(md_path)

        logger.info(f"入参校验通过，chunks数量为{len(chunks)}")
        return chunks, md_path

    def _step02_generate_vectors(self, chunks: List[Dict]) -> List[Dict]:
        """
        向量化核心步骤2：批量生成稠密/稀疏双向量
        核心逻辑：
            1. 文本拼接：item_name（商品名称）+ 换行 + content（切片内容）
            2. 批量调用：传入拼接后的文本，生成批量双向量
            3. 向量绑定：为每个切片复制原数据，新增dense_vector/sparse_vector字段
        参数：
            texts_to_embed: 文本切片列表
        返回：
            List[Dict[str, str]] - 带向量字段的文本切片列表
        关键配置：
            batch_size: 每批处理batch_size条，可根据服务器显存大小调整
        """

        logger.info("2. chunks向量化")
        chunks_with_vector = []

        # bge向量模型每次的批处理数量
        batch_size = 5
        # chunks数量
        chunks_count = len(chunks)
        for i in range(0, chunks_count, batch_size):
            start_index = i + 1
            end_index = min(start_index + batch_size, chunks_count)
            logger.info(f"准备批量生成第【{start_index}-{end_index}】条chunks的双向量")

            # （1）取出准备向量化的chunks列表
            batch_chunks = deepcopy(chunks[i: i + batch_size])

            # （2）将准备向量化的chunks拼接成文本
            batch_texts = []
            for chunk in batch_chunks:
                parent_title = chunk.get("parent_title")
                part = chunk.get("part")
                content = chunk.get("content")
                item_name = chunk.get("item_name")

                if part > 1:
                    # 将标题添加到内容开头，让模型生成的向量在后续检索中更加准确
                    chunk_text = f"{item_name}\n{parent_title}\n\n{content}"
                else:
                    chunk_text = f"{item_name}\n{content}"
                batch_texts.append(chunk_text)

            # （3）将chunks拼接后的文本向量化
            vectors = generate_embeddings(batch_texts)
            if not vectors:
                raise RuntimeError(f"位于{i + 1}-{i + batch_size - 1}的chunk向量化失败")

            # （4）将双向量绑定到对应的chunk上
            for j, chunk in enumerate(batch_chunks):
                chunk["dense_vector"] = vectors["dense"][j]
                chunk["sparse_vector"] = vectors["sparse"][j]
            chunks_with_vector.extend(batch_chunks)
            logger.info(f"第【{start_index}-{end_index}】条chunks的双向量生成成功")

        logger.info(f"chunks向量化完成，向量化的chunk数量为{len(chunks_with_vector)}")
        return chunks_with_vector
