# 当前节点图状态初始值
from app.query_process.agent.nodes.node_item_name_confirm import NodeItemNameConfirm
from app.query_process.agent.state import create_query_state

# 当前节点图状态初始值
init_state = create_query_state(
    session_id="test_session_001",
    # original_query = "烫金机怎么用？",
    # original_query = "HAK180烫金机",
    original_query="怎么调他的转印温度？",
    is_stream=True
)

# 执行节点的业务调用
node_item_name_confirm = NodeItemNameConfirm()
final_state = node_item_name_confirm(init_state)
