# 获取项目所在路径
import json

from app.import_process.agent.nodes.node_import_milvus import NodeImportMilvus
from app.import_process.agent.state import create_import_state
from app.utils.path_util import PROJECT_ROOT

# 组装文件的绝对路径
chunks_path = PROJECT_ROOT / "other/output/hak180产品安全手册_20260401185904/chunks_with_vector.json"
# 读取切片
chunks_json = chunks_path.read_text(encoding="utf-8")
# 将json字符串chunks转成列表
chunks = json.loads(chunks_json)

# 当前节点图状态初始值
init_state = create_import_state(
    task_id="task_001",
    chunks=chunks
)

# 执行节点的业务调用
node_import_milvus = NodeImportMilvus()
final_state = node_import_milvus(init_state)
