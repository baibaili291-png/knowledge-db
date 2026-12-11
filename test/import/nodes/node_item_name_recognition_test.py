import json
import os

from app.import_process.agent.nodes.node_item_name_recognition import NodeItemNameRecognition
from app.import_process.agent.state import create_import_state
from app.utils.path_util import PROJECT_ROOT

chunk_path = PROJECT_ROOT / "other/output/hak180产品安全手册_20260401185904/chunks.json"
chunk_json = chunk_path.read_text(encoding="utf-8")
# print(type(chunk_json))
chunk_list = json.loads(chunk_json)
# print(type(chunk_list))

md_path = os.path.join(PROJECT_ROOT, "other", "output", "hak180产品安全手册_20260401185904",
                       "hak180产品安全手册_new.md")

init_state = create_import_state(
    tast_id="task_001",
    file_title="hak180产品安全手册",
    chunks=chunk_list,
    md_path=md_path
)

node_item_name_recognition = NodeItemNameRecognition()
final_state = node_item_name_recognition(init_state)

# 将chunks中的内容进行备份
# backup_path = os.path.join(PROJECT_ROOT, "output", "hak180产品安全手册", "chunks_with_item_name.json")
# with open(backup_path, "w", encoding="utf-8") as f:
#     json.dump(final_state["chunks"], f, ensure_ascii=False, indent=2)
# logger.info(f"Chunk结果备份成功，备份文件路径：{backup_path}")
