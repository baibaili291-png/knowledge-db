import os

from app.import_process.agent.nodes.node_pdf_to_md import NodePdfToMd
from app.import_process.agent.state import create_import_state
# 获取项目所在路径
from app.utils.path_util import PROJECT_ROOT

# 组装文件的绝对路径
pdf_path = os.path.join(PROJECT_ROOT, "other", "doc", "hak180产品安全手册.pdf")
# 组装输出路径
local_dir = os.path.join(PROJECT_ROOT, "other", "output")

# 当前节点图状态初始值
init_state = create_import_state(
    task_id="task_001",
    pdf_path=pdf_path,
    local_dir=local_dir
)

# 执行节点的业务调用
node_pdf_to_md = NodePdfToMd()
final_state = node_pdf_to_md(init_state)
