from app.core.logger import logger
from app.query_process.agent.nodes.node_rrf import NodeRrf

logger.info("开始测试: RRF 融合节点")

# 模拟两路检索结果
mock_state = {
    "embedding_chunks": [
        {"entity": {"chunk_id": "chunk_1", "content": "向量搜索结果#1"}},
        {"entity": {"chunk_id": "chunk_2", "content": "向量搜索结果#2"}},
        {"entity": {"chunk_id": "chunk_3", "content": "向量搜索结果#3"}},
    ],
    "hyde_embedding_chunks": [
        {"entity": {"chunk_id": "chunk_1", "content": "HyDE搜索结果#1"}},
        {"entity": {"chunk_id": "chunk_4", "content": "HyDE搜索结果#2"}},
        {"entity": {"chunk_id": "chunk_2", "content": "HyDE搜索结果#3"}},
    ]
}

logger.info("【输入状态】:")
logger.info(f"  embedding_chunks: {len(mock_state['embedding_chunks'])} 条")
logger.info(f"  hyde_embedding_chunks: {len(mock_state['hyde_embedding_chunks'])} 条")
logger.info("-" * 60)

node_rrf = NodeRrf()
result = node_rrf.process(mock_state)

logger.info("【融合结果】:")
for i, chunk in enumerate(result["rrf_chunks"], 1):
    logger.info(f"[{i}] {chunk.get('chunk_id')} - {chunk.get('content')}")

logger.info("测试完成")
