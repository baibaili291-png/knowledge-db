from time import sleep

from app.core.logger import logger
from app.query_process.agent.main_graph import QueryWorkflow
from app.query_process.agent.state import create_query_state

# 定义初始状态
initial_state = create_query_state(
    task_id="task_001",
    session_id="query_20260331_001",
    original_query="如何使用万用表测量电压？"
)

# 流式输出测试
for chunk in QueryWorkflow.create_and_run(initial_state, True):
    sleep(1)
    node_name, node_state = next(iter(chunk.items()))
    logger.info(f"【{node_name}】流式输出结果如下：\n{node_state}")

# 绘制图结构
logger.info("图结构:")
query_workflow = QueryWorkflow()
query_workflow.draw_graph()
