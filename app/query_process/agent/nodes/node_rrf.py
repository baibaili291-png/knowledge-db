from typing import List, Dict, Any, Tuple

from app.core.logger import logger
from app.query_process.agent.node_base import NodeBase
from app.query_process.agent.state import QueryState


class NodeRrf(NodeBase):
    """
    节点功能：Reciprocal Rank Fusion
    流程：将多路召回的结果（向量、HyDE）进行加权融合排序，提高相关性
    """

    # 覆盖基类的 name 属性，标识节点名称
    name: str = "node_rrf"

    def process(self, state: QueryState) -> QueryState:
        # 1. 各路搜索的结果（排除网络搜索: reranK节点做）
        vector_search_chunks = state.get("embedding_chunks") or []
        hyde_search_chunks = state.get("hyde_embedding_chunks") or []

        # 2. 为不同路的搜索结果设置不同的权重
        search_source = {
            "vector_search_result": (self._normalize_input(vector_search_chunks), 1.0),
            "hyde_search_result": (self._normalize_input(hyde_search_chunks), 1.0)
        }

        # 3. 构建rrf_inputs
        rrf_inputs = list(search_source.values())
        logger.info(f"向量搜索：(chunk数量：{len(rrf_inputs[0][0])}, 权重：{rrf_inputs[0][1]})")
        logger.info(f"Hyde搜索：(chunk数量：{len(rrf_inputs[1][0])}, 权重：{rrf_inputs[1][1]})")

        # 4. 利用RRF的计算公式去获取到所有路查询到的所有chunk对应的score
        rrf_merge_results = self._rrf_merge(rrf_inputs, k=60, max_results=10)

        # 5. 获取rrf_chunks（只取文档，不要分数）
        rrf_chunk_list = [doc for doc, _ in rrf_merge_results]
        logger.info(f"RRF融合完成，返回{len(rrf_chunk_list)}条结果")
        state['rrf_chunks'] = rrf_chunk_list

        # 6. 记录分数范围（便于调试）
        rrf_score_list = [score for _, score in rrf_merge_results]
        if rrf_score_list:
            logger.info(f"分数范围: [{min(rrf_score_list):.6f}, {max(rrf_score_list):.6f}]")
        else:
            logger.info("RRF无本地检索结果（联网模式下由网络搜索单独提供资料）")

        return state

    def _normalize_input(self, rrf_input: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        统一处理各路检索到的结果
        :param rrf_input:   各路不同数据结构的检索结果
        :return:            统一处理后的标准数据结构的检索结果
        """
        diff_path_result = []
        # 检验各路检索结果
        if not rrf_input:
            return diff_path_result

        # 取出各路检索结果中的chunks
        for doc in rrf_input:
            if not isinstance(doc, dict):
                continue
            entity = doc.get("entity")
            if not entity:
                continue
            diff_path_result.append(entity)

        return diff_path_result

    def _rrf_merge(self,
                   rrf_inputs: List[Tuple[List[Dict[str, Any]], float]],
                   k: int = 60,
                   max_results: int = None) -> List[Tuple[Dict[str, Any], float]]:
        """
        利用 RRF 公式计算每一个文档的总得分
        :param rrf_inputs:  列表，每个元素是(各路的搜索结果列表, 权重)的元组
        :param k:           平滑参数(RFF常数)，通常取 60
        :param max_results: 合并完之后返回的文档数，None 表示全部
        :return:            合并以及排序后的文档列表，[(元素, RRF 得分), ...] 按得分降序
        """
        chunk_score_dict = {}  # 存放所有 chunk 的 RRF 计算后的分数值
        chunk_data_dict = {}  # 存放所有 chunk 的文档数据

        # 遍历各路各chunk，计算出每一个chunk的RRF总得分
        for rrf_input, weight in rrf_inputs:
            # rank：文档在该路中的排名位置（从1开始）；doc：一个完整的chunk
            for rank, doc in enumerate(rrf_input, start=1):
                chunk_id = doc.get("chunk_id")
                # RRF公式: score += weight / (k + rank)   多路中可能会命中同一个chunk，所以需要累加
                chunk_score_dict[chunk_id] = chunk_score_dict.get(chunk_id, 0) + weight / (k + rank)
                # 使用setdefault保留首次遇到的文档版本(只记录第一次)
                chunk_data_dict.setdefault(chunk_id, doc)
                logger.info(f"chunk_id: {chunk_id}, score: {chunk_score_dict[chunk_id]}")

        # 按得分降序排序
        sorted_results = sorted(
            # 构造一个元素列表，元素是(chunk, RRF得分)
            [(chunk_data_dict.get(chunk_id), score) for chunk_id, score in chunk_score_dict.items()],
            key=lambda x: x[1],  # 排序时看每个元素的第2个值（也就是分数）
            reverse=True  # 降序
        )

        # 动态截取前max_results条
        return sorted_results[:max_results] if max_results else sorted_results
