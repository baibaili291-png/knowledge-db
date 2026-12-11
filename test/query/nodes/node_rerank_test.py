from app.core.logger import logger
from app.query_process.agent.nodes.node_rerank import NodeRerank

logger.info("开始测试: 重排序节点 (RerankNode)")

mock_state = {
    "rewritten_query": "怎么测这块主板的短路问题？",
    "rrf_chunks": [
        {"chunk_id": "local_1", "title": "主板维修手册",
         "content": "主板短路通常表现为通电后风扇转一下就停，可以使用万用表的蜂鸣档测量。"},
        {"chunk_id": "local_2", "title": "闲聊",
         "content": "今天中午去吃猪脚饭吧，这块主板外观很漂亮。"},
    ],
    "web_search_docs": [
        {"url": "https://example.com/repair", "title": "短路查修指南",
         "snippet": "主板通电前先打各主供电电感对地阻值，阻值偏低就是短路。"},
        {"url": "https://example.com/news", "title": "科技新闻",
         "snippet": "苹果发布新款手机，A系列芯片性能提升20%。"},
    ],
}

logger.info("【输入状态】:")
logger.info(f"  查询: {mock_state['rewritten_query']}")
logger.info(f"  本地文档: {len(mock_state['rrf_chunks'])} 篇")
logger.info(f"  网络文档: {len(mock_state['web_search_docs'])} 篇")

node_rerank = NodeRerank()
result = node_rerank.process(mock_state)

logger.info("【重排序结果】:")
for i, doc in enumerate(result["reranked_docs"], 1):
    score = doc.get('score')
    score_str = f"{score:.4f}" if score is not None else "N/A"
    logger.info(f"[{i}] score={score_str} | {doc['source']:5} | {doc['content'][:50]}...")

logger.info("测试完成")
