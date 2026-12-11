from typing import List, Dict, Any

from app.core.logger import logger
from app.lm.reranker_http_utils import rerank_documents_by_bailian, rerank_documents_by_siliconflow
from app.query_process.agent.node_base import NodeBase
from app.query_process.agent.state import QueryState

# -----------------------------
# Rerank / TopK 全局常量
# -----------------------------
# 动态 TopK 硬上限：最多取前 N 条（<=10）
RERANK_MAX_TOP_K: int = 10
# 最小 TopK：至少保留前 N 条（>=1，且 <= RERANK_MAX_TOP_K）
RERANK_MIN_TOP_K: int = 3  # 总数最少条数

# 断崖阈值（绝对，判断高分文档）
RERANK_GAP_ABS: float = 0.5
# 断崖阈值（相对，判断低分文档）
RERANK_GAP_RATIO: float = 0.25


class NodeRerank(NodeBase):
    """
    节点功能：使用 Cross-Encoder 模型对 RRF 后的结果进行精确打分重排。
    流程: 合并多源文档 → Reranker 计算相关性 → 断崖检测动态截断
    """

    # 覆盖基类的 name 属性，标识节点名称
    name: str = "node_rerank"

    def process(self, state: QueryState) -> QueryState:
        """
        执行重排序
        :param state: 需包含 rrf_chunks、web_search_docs、rewritten_query
        :return: 更新后的 state，包含 reranked_docs
        """

        # 1. 获取rrf结果、网络搜索结果和重写的问题
        rewritten_query = state.get("rewritten_query") or state.get("original_query") or ""
        rrf_chunks = state.get("rrf_chunks") or []
        web_search_docs = state.get("web_search_docs") or []

        # 2. 合并多源文档
        merged_multi_docs = self._merge_multi_source_docs(rrf_chunks, web_search_docs)

        # 3. Rerank精排（精排打分）
        reranked_docs = self._rerank_merged_docs(merged_multi_docs, rewritten_query)

        # 4. 动态top_k截取（断崖检测）
        cutoff_docs = self._cliff_cutoff(reranked_docs)

        # 5. 更新state
        state['reranked_docs'] = cutoff_docs

        return state

    def _merge_multi_source_docs(self,
                                 rrf_chunks: List[Dict[str, Any]],
                                 web_search_docs: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """合并本地RRF结果和网络搜索结果为统一格式"""
        final_docs = []
        # 1. 获取本地RRF的文档
        for rrf_doc in rrf_chunks:
            if not isinstance(rrf_doc, dict):
                logger.warning(f"RRF结果中有chunk的格式错误，将抛弃该条chunk：{rrf_doc}")
                continue
            final_docs.append(
                {
                    "chunk_id": rrf_doc.get('chunk_id'),
                    "title": rrf_doc.get('title'),
                    "content": rrf_doc.get('content'),
                    "url": "",
                    "source": "local"
                }
            )

        # 2. 获取web远程的文档
        for web_doc in web_search_docs:
            if not isinstance(web_doc, dict):
                logger.warning(f"网络搜索结果中出现错误格式，将抛弃该项结果：{web_doc}")
                continue
            final_docs.append(
                {
                    "chunk_id": None,
                    "title": web_doc.get("title"),
                    "content": web_doc.get('snippet'),
                    "url": web_doc.get("url"),
                    "source": "web"
                }
            )

        logger.info(f"收集到准备进行Rerank精排的文档数量为{len(final_docs)}")
        return final_docs

    def _rerank_merged_docs(self, merged_multi_docs: List[Dict[str, Any]], rewritten_query: str) -> List[
        Dict[str, Any]]:
        """使用Reranker模型对文档进行精排"""
        if not merged_multi_docs:
            return []

        try:
            contents = [doc.get("content") for doc in merged_multi_docs]
            # Query和Document联合编码，精度更高
            rerank_scores = rerank_documents_by_bailian(rewritten_query, contents)
            # **：字典解包加上score后组成新的字典
            scored_docs = [{**doc, "score": score} for doc, score in zip(merged_multi_docs, rerank_scores)]
            # 排序
            sorted_score_docs = sorted(scored_docs, key=lambda x: x["score"], reverse=True)

            logger.info("Rerank重排序成功")
            return sorted_score_docs
        except Exception as e:
            logger.error(f"Rerank重排序失败：{str(e)}")
            return [{**doc, "score": 0} for doc in merged_multi_docs]

    def _cliff_cutoff(self, reranked_docs: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """断崖检测截断：相邻得分差距超过阈值时截断"""
        if not reranked_docs:
            return []

        # 最多几条：10条或全部文档
        upper_bound = min(RERANK_MAX_TOP_K, len(reranked_docs))
        # 最少几条：3条或全部文档（此时全部文档数量小于3）
        lower_bound = min(RERANK_MIN_TOP_K, upper_bound)

        # 默认值：取满硬上限（最多10条），即全部召回不做截断
        cutoff_pos = upper_bound

        # 遍历范围：从min_top_k-1到max_top_k-2（索引从0开始），检测相邻两个文档的分数差
        # 例：min_top_k=3，max_top_k=10 → 遍历i=2,3,4,5,6,7,8（对应第3~9条文档，检测与下一条的差距）
        for idx in range(lower_bound - 1, upper_bound - 1):
            current_score = reranked_docs[idx].get("score")
            next_score = reranked_docs[idx + 1].get("score")

            if current_score is None or next_score is None:
                continue

            # 计算相邻文档的分数绝对差距（已经降序，gap≥0）
            abs_gap = abs(current_score - next_score)
            # 计算相对差距：绝对差距 / 当前文档分数（+1e-6避免除数为0/极小值，防止程序报错）
            # 1e-6 是 Python 中科学计数法的写法，等价于 0.000001（10 的负 6 次方，也就是百万分之一）
            rel_gap = abs_gap / (abs(current_score) + 1e-6)

            # 触发断崖截断条件：绝对差距≥绝对阈值 OR 相对差距≥相对阈值
            # 满足任一条件，说明下一条文档相关性骤降，截断在当前位置
            if abs_gap >= RERANK_GAP_ABS or rel_gap >= RERANK_GAP_RATIO:
                cutoff_pos = idx + 1
                break

        logger.info(f"断崖检测截断后还剩{cutoff_pos}条")
        return reranked_docs[:cutoff_pos]
