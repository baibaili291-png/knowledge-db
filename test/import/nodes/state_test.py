# ❌ 缺少默认参数
from app.core.logger import logger
from app.import_process.agent.state import create_import_state
from app.utils.format_utils import format_state
# initial_state = ImportGraphState(
#     task_id="task_001",
#     local_file_path="万用表的使用.txt"
# )

# ✅ 创建默认状态
state = create_import_state(local_file_path="万用表RS-12的使用.pdf")
logger.info(format_state(state))
