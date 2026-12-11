import os.path

from app.core.logger import logger
from app.import_process.agent.main_graph import ImportWorkflow
from app.import_process.agent.state import create_import_state
from app.utils.path_util import PROJECT_ROOT

# 定义输入文件路径
local_file = os.path.join(PROJECT_ROOT, "other", "doc", "迅饶网关与小米产品通讯配置说明.pdf")

# 定义输出目录
local_dir = os.path.join(PROJECT_ROOT, "other", "output")

# 定义初始状态
state = create_import_state(
    task_id="task_demo",
    local_file_path=local_file,
    local_dir=local_dir
)

# 创建工作流实例
ImportWorkflow.create_and_run(state)

logger.info(f"工作流执行完成")
