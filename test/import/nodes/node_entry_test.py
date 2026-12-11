from app.import_process.agent.nodes.node_entry import NodeEntry
from app.import_process.agent.state import create_import_state

import_state = create_import_state(
    task_id="task_001",
    local_file_path="  ./other/doc/HUAWEI MateStation S 12代酷睿版 用户指南-(PUC,Windows11_02,zh-cn).pdf \t",
    local_dir="./other/output"
)
node_entry = NodeEntry()
node_entry(import_state)
