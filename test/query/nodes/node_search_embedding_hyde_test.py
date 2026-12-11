# 当前节点图状态初始值
from app.query_process.agent.nodes.node_search_embedding_hyde import NodeSearchEmbeddingHyde
from app.query_process.agent.state import create_query_state

init_state = create_query_state(
    session_id="test_session_001",
    rewritten_query="HAK180 烫金机怎么调转印温度？",
    item_names=["HAK180烫金机"],
    is_stream=True
)

# 执行节点的业务调用
node_search_embedding_hyde = NodeSearchEmbeddingHyde()
final_state = node_search_embedding_hyde(init_state)
