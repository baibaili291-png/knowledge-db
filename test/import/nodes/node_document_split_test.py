import os
from pathlib import Path

from app.import_process.agent.nodes.node_document_split import NodeDocumentSplit
from app.import_process.agent.state import create_import_state
# 获取项目所在路径
from app.utils.path_util import PROJECT_ROOT

if __name__ == '__main__':
    # 组装文件的绝对路径
    md_path = os.path.join(PROJECT_ROOT, "other", "20260409", "c04e90b4-50bc-4b12-8766-bebfb5cc303b", "华为擎云W515 用户指南-(PanguV,KOS_05,zh-cn)",
                           "华为擎云W515 用户指南-(PanguV,KOS_05,zh-cn)_new.md")
    md_content = Path(md_path).read_text(encoding="utf-8")

    # 当前节点图状态初始值
    init_state = create_import_state(
        task_id="task_001",
        md_path=md_path,
        md_content=md_content,
        file_title="hak180产品安全手册"
    )

    # 执行文档切分节点
    node_document_split = NodeDocumentSplit()
    final_state = node_document_split(init_state)
