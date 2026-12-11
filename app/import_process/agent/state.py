from copy import deepcopy
from typing import TypedDict


class ImportState(TypedDict):
    """
    图的状态定义，包含所有节点产生和消费的数据字段。
    TypedDict 让我们在代码中能有自动补全和类型检查。
    使用字典式访问（如state["session_id"]、state.get("embedding_chunks")）
    """
    task_id: str  # 任务唯一ID，用于追踪日志

    # --- 流程控制标记 ---
    is_md_read_enabled: bool  # 是否启用 Markdown 读取路径
    is_pdf_read_enabled: bool  # 是否启用 PDF 读取路径

    # --- 切块相关 ---
    is_normal_split_enabled: bool
    is_silicon_flow_api_enabled: bool
    is_advanced_split_enabled: bool
    is_vllm_enabled: bool

    # --- 路径相关 ---
    local_dir: str  # 当前工作目录或输出目录
    local_file_path: str  # 原始输入文件路径
    file_title: str  # 文件标题（文件名去后缀）
    pdf_path: str  # PDF 文件路径 (如果输入是PDF)
    md_path: str  # Markdown 文件路径 (转换后或直接输入的)
    split_path: str  # 分块后的文件路径
    embeddings_path: str  # 向量数据库文件路径

    # --- 内容数据 ---
    md_content: str  # Markdown 的全文内容
    chunks: list  # 切片后的文本列表，包含 metadata
    item_name: str  # 识别出的主体名称 (如: "万用表")，用于增强检索

    # --- 数据库相关 ---
    embeddings_content: list  # 包含向量数据的列表，准备写入 Milvus


# 建议定一个初始化对象，方便后续使用
# 定义图状态的默认初始值
default_import_state: ImportState = {
    "task_id": "",
    "is_pdf_read_enabled": False,
    "is_md_read_enabled": False,
    "is_normal_split_enabled": True,
    "is_silicon_flow_api_enabled": True,
    "is_advanced_split_enabled": False,
    "is_vllm_enabled": False,
    "local_dir": "",
    "local_file_path": "",
    "pdf_path": "",
    "md_path": "",
    "file_title": "",
    "split_path": "",
    "embeddings_path": "",
    "md_content": "",
    "chunks": [],
    "item_name": "",
    "embeddings_content": []
}


def create_import_state(**override_args) -> ImportState:
    """
    创建默认状态，支持覆盖
    优势：
    ✅ 自动填充所有字段的默认值
    ✅ 只需传需要覆盖的字段
    ✅ 避免遗漏字段
    ✅ 深拷贝隔离，避免污染全局状态
    ✅ 代码更简洁、可读性更好
    用法:state = create_default_state(task_id="task_001", local_file_path="doc.pdf")
    :param override_args: 要覆盖的字段（关键字参数解包）
    :return: 新的状态实例
    """
    # 深拷贝：字典里嵌套的字典也会生成新的地址，不会对原对象产生影响，浅拷贝中嵌套的字典仍让是原对象时的地址
    state = deepcopy(default_import_state)
    # 覆盖字段默认值，其余未覆盖到的字段不变
    # update()：批量更新字典中的键值对
    state.update(override_args)
    # 返回创建好的状态字典实例
    return state


def get_default_import_state() -> ImportState:
    """
    返回一个新的状态实例，避免全局变量污染
    :return: 新的状态实例
    """
    return deepcopy(default_import_state)
