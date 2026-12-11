import json
from app.clients.milvus_utils import hybrid_search, create_hybrid_search_requests, get_milvus_client
from app.conf.milvus_config import milvus_config
from app.core.logger import logger
from app.lm.embedding_utils import generate_embeddings
from app.query_process.agent.node_base import NodeBase
from app.query_process.agent.state import QueryState


class NodeSearchEmbedding(NodeBase):
    """
    节点功能：基于已确认主体名+改写后的用户问题，执行Milvus向量数据库混合检索
    """

    # 覆盖基类的 name 属性，标识节点名称
    name: str = "node_search_embedding"

    def process(self, state: QueryState) -> QueryState:
        """
        核心节点函数：基于已确认商品名+改写后的用户问题，执行Milvus向量数据库混合检索
        流程：用户问题向量化 → 构造带商品名过滤的混合搜索请求 → 执行稠密+稀疏混合检索 → 返回检索结果
        :param state: Dict - 会话状态字典，包含上游传递的核心信息，关键字段：
                      {
                          "session_id": str,        # 会话唯一标识
                          "rewritten_query": str,   # step4改写后的完整用户问题（含商品名）
                          "item_names": list[str],  # step7已确认的标准化商品名列表
                          "is_stream": bool/None    # 是否为流式响应，可选
                      }
        :return: Dict - 检索结果字典，仅包含embedding_chunks字段，供下游节点使用：
                 {
                     "embedding_chunks": List[Dict]  # Milvus检索结果列表，无结果则为空列表
                                                     # 每个元素为一条匹配的向量数据，含业务字段
                 }
        """
        # 联网问答模式：跳过本地向量检索，只走联网搜索（避免无商品名时的无谓检索）
        if state.get("web_only"):
            logger.info("联网问答模式：跳过本地向量检索")
            return {"embedding_chunks": []}

        # 1. 获取Milvus客户端
        logger.info("1. 获取Milvus客户端")
        client = get_milvus_client()
        if client is None:
            raise RuntimeError("Milvus客户端初始化失败，请检查配置")
        logger.info("Milvus客户端初始化成功")

        # 2. 向量化问题
        logger.info("2. 向量化问题")
        query = state.get("rewritten_query") or state.get("original_query")
        if not query:
            raise ValueError("用户问题缺失，请提供有效的用户问题")
        vectors = generate_embeddings([query])
        dense_vector = vectors.get("dense")[0]
        sparse_vector = vectors.get("sparse")[0]
        logger.info("问题向量化成功")

        # 3. 构建混合搜索请求
        logger.info("3. 构建混合搜索请求")
        item_names = state.get("item_names")
        expr = None
        if not item_names:
            logger.warning("商品名称列表为空，将进行全库检索")
        else:
            # 构建过滤条件表达式
            # 处理item_names中的引号，防止注入或语法错误
            # 示例：item_names = ["苹果", "华为"]，构建的过滤条件表达式为：item_name IN ['苹果', '华为']
            # expr = "item_name IN [%s]" % ",".join(["'%s'" % item_name for item_name in state.get("item_names")])
            filter_expr = ",".join(json.dumps(item_name, ensure_ascii=False) for item_name in item_names)
            expr = f"item_name IN [{filter_expr}]"
        hybrid_search_requests = create_hybrid_search_requests(
            dense_vector=dense_vector,
            sparse_vector=sparse_vector,
            expr=expr,
            limit=10  # 单向量检索返回数量（后续会再过滤为5，预留更多结果做重排序）
        )
        logger.info("混合搜索请求构建完成")

        # 4. 开始混合向量检索
        logger.info("4. 开始混合向量检索")
        embedding_chunks = hybrid_search(
            client=client,
            collection_name=milvus_config.chunks_collection,
            reqs=hybrid_search_requests,
            ranker_weights=[0.8, 0.2],  # 稠/稀疏向量评分权重配比（可按业务调优）
            norm_score=True,  # 开启评分归一化，将距离值转为0-1区间的相似度评分
            limit=5,  # 最终返回的TOP5相似度最高结果
            output_fields=["chunk_id", "content", "title", "item_name"]  # 指定返回的业务字段
        )
        logger.info("混合向量检索完成")

        return {"embedding_chunks": embedding_chunks[0] if embedding_chunks else []}
