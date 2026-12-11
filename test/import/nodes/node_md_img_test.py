import os

from app.import_process.agent.nodes.node_md_img import NodeMdImg
from app.import_process.agent.state import create_import_state
# 获取项目所在路径
from app.utils.path_util import PROJECT_ROOT

# 组装文件路径
md_name = os.path.join("other", "output", "hak180产品安全手册_20260401185904", "hak180产品安全手册.md")
# 组装文件的绝对路径
md_path = os.path.join(PROJECT_ROOT, md_name)

# 当前节点图状态初始值
init_state = create_import_state(
    task_id="task_001",
    md_path=md_path,
    md_content=""
)

# 执行节点的业务调用
node_md_img = NodeMdImg()
final_state = node_md_img(init_state)
