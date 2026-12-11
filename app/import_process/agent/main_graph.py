from typing import Optional

from dotenv import load_dotenv
from langgraph.constants import END
from langgraph.graph import StateGraph

from app.import_process.agent.nodes.node_bge_embedding import NodeBgeEmbedding
from app.import_process.agent.nodes.node_document_split import NodeDocumentSplit
from app.import_process.agent.nodes.node_entry import NodeEntry
from app.import_process.agent.nodes.node_import_milvus import NodeImportMilvus
from app.import_process.agent.nodes.node_item_name_recognition import NodeItemNameRecognition
from app.import_process.agent.nodes.node_md_img import NodeMdImg
from app.import_process.agent.nodes.node_pdf_to_md import NodePdfToMd
from app.import_process.agent.state import ImportState

# 初始化环境变量：必须在配置读取前执行，确保后续节点能获取到环境变量中的配置信息
# override：.env环境变量可以覆盖系统环境变量，默认False
load_dotenv(override=True)


class ImportWorkflow:
    """
    知识库导入工作流类
    封装LangGraph工作流的构建、编译、执行逻辑，支持自定义配置和多实例运行
    """

    def __init__(self):
        """初始化工作流：创建状态图、注册节点、定义路由规则"""
        # 1. 初始化LangGraph状态图
        self._workflow = StateGraph(ImportState)
        # 2. 初始化所有业务节点（实例属性，支持多实例隔离）
        self._init_nodes()
        # 3. 注册节点到工作流
        self._register_nodes()
        # 4. 设置入口和路由规则
        self._setup_routes()
        # 5. 编译工作流（懒加载，首次执行时编译）
        # Option：表示这个属性可能有，也可能为None
        self._compiled_app: Optional[object] = None

    def _init_nodes(self):
        """初始化所有业务节点（私有方法，封装节点创建逻辑）"""
        self._node_entry = NodeEntry()
        self._node_pdf_to_md = NodePdfToMd()
        self._node_md_img = NodeMdImg()
        self._node_document_split = NodeDocumentSplit()
        self._node_item_name_recognition = NodeItemNameRecognition()
        self._node_bge_embedding = NodeBgeEmbedding()
        self._node_import_milvus = NodeImportMilvus()

    def _register_nodes(self):
        """注册所有节点到工作流（私有方法，统一管理节点注册）"""
        # 节点标识与实例属性名保持一致，便于维护
        self._workflow.add_node(self._node_entry.name, self._node_entry)
        self._workflow.add_node(self._node_pdf_to_md.name, self._node_pdf_to_md)
        self._workflow.add_node(self._node_md_img.name, self._node_md_img)
        self._workflow.add_node(self._node_document_split.name, self._node_document_split)
        self._workflow.add_node(self._node_item_name_recognition.name, self._node_item_name_recognition)
        self._workflow.add_node(self._node_bge_embedding.name, self._node_bge_embedding)
        self._workflow.add_node(self._node_import_milvus.name, self._node_import_milvus)

    def _route_after_entry(self, state: ImportState) -> str:
        """入口节点后的条件路由函数（私有方法，封装路由逻辑）"""
        # 分支1：开启PDF导入 → 执行PDF转MD，再走后续流程
        if state["is_pdf_read_enabled"]:
            return self._node_pdf_to_md.name
        # 分支2：开启MD直接导入 → 跳过PDF转MD，直接执行MD图片处理
        elif state["is_md_read_enabled"]:
            return self._node_md_img.name
        # 分支3：未开启任何导入配置 → 直接终止工作流（END是LangGraph内置结束常量）
        else:
            return END

    def _setup_routes(self):
        """设置工作流路由规则（私有方法，封装边的定义）"""
        # 设置入口节点
        self._workflow.set_entry_point(self._node_entry.name)

        # 注册条件路由边
        self._workflow.add_conditional_edges(
            self._node_entry.name,
            self._route_after_entry,
            {
                self._node_pdf_to_md.name: self._node_pdf_to_md.name,
                self._node_md_img.name: self._node_md_img.name,
                END: END
            }
        )

        # 注册静态顺序边
        # PDF转MD完成 → MD图片处理
        self._workflow.add_edge(self._node_pdf_to_md.name, self._node_md_img.name)
        # MD处理完成 → 文档分块
        self._workflow.add_edge(self._node_md_img.name, self._node_document_split.name)
        # 分块完成 → 项目名识别
        self._workflow.add_edge(self._node_document_split.name, self._node_item_name_recognition.name)
        # 项目名识别完成 → BGE向量化
        self._workflow.add_edge(self._node_item_name_recognition.name, self._node_bge_embedding.name)
        # 向量化完成 → 导入Milvus向量库
        self._workflow.add_edge(self._node_bge_embedding.name, self._node_import_milvus.name)
        # Milvus入库完成 → 工作流执行结束（END是内置结束节点）
        self._workflow.add_edge(self._node_import_milvus.name, END)

    def compile(self):
        """编译工作流（公开方法，支持手动触发编译）"""
        if not self._compiled_app:
            self._compiled_app = self._workflow.compile()
        return self._compiled_app

    def run(self, initial_state: ImportState, stream: bool = False):
        """
        统一执行入口，支持切换invoke/stream
        :param initial_state:  初始状态对象
        :param stream: 是否是流式输出
        """
        if not self._compiled_app:
            self.compile()
        if stream:
            return self._compiled_app.stream(initial_state)
        else:
            return self._compiled_app.invoke(initial_state)

    def draw_graph(self) -> None:
        """绘制图结构"""
        if not self._compiled_app:
            self.compile()
        self._compiled_app.get_graph().print_ascii()

    @classmethod
    def create_and_run(cls, initial_state: ImportState, stream: bool = False):
        """
        快捷方法：创建工作流实例并立即执行（兼容原有函数式调用习惯）
        :param initial_state: 初始状态对象
        :param stream: 是否是流式输出
        """
        # 创建类实例
        workflow = cls()
        return workflow.run(initial_state, stream)

    @property
    def compiled_app(self):
        if not self._compiled_app:
            self.compile()
        return self._compiled_app
