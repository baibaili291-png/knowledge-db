from app.core.logger import logger
from app.query_process.agent.state import create_query_state

# ✅ 创建默认状态
state = create_query_state(
    task_id="task_001",
    session_id="query_20260331_001",
    original_query="如何使用万用表测量电压？"
)

logger.info(state)
