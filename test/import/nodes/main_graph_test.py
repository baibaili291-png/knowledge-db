from app.core.logger import logger
from app.import_process.agent.main_graph import ImportWorkflow
from app.import_process.agent.state import create_import_state

logger.info("===== 开始测试 =====")

initial_state = create_import_state(
    task_id="task_001",
    local_file_path="万用表的使用.pdf"
)

# 只输出更最终的状态值（字典形式），不包含节点名称、执行日志、元数据等额外信息
# 执行工作流并返回最终状态

# 1. 非流式输出
# final_state = ImportWorkflow.create_and_run(initial_state, False)
# logger.info(f"工作流执行完成！最终状态: {final_state}")

# 2. 流式输出
final_state = None
for chunk in ImportWorkflow.create_and_run(initial_state, True):
    node_name, node_state = next(iter(chunk.items()))
    final_state = node_state
    logger.info(f"【{node_name}】流式输出，local_file_path={node_state['local_file_path']}")
    pass
logger.info(f"工作流执行完成！最终状态: {final_state}")

# 3. 绘制图结构
logger.info("图结构:")
# uv add grandalf
ImportWorkflow().compiled_app.get_graph().print_ascii()

logger.info("===== 测试结束 =====")
