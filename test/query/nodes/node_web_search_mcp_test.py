# 当前节点图状态初始值
from app.query_process.agent.nodes.node_web_search_mcp import NodeWebSearchMcp
from app.query_process.agent.state import create_query_state

init_state = create_query_state(
    rewritten_query="HAK 180 在出厂默认状态下，若想在纸张上只把烫金膜转印到顶部 50 mm–170 mm 的局部区域，应在操作面板上如何设置"
)

# 执行节点的业务调用
node_web_search_mcp = NodeWebSearchMcp()
final_state = node_web_search_mcp(init_state)
