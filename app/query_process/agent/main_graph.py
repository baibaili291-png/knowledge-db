from typing import Optional

from dotenv import load_dotenv
from langgraph.constants import END
from langgraph.graph import StateGraph

from app.query_process.agent.nodes.node_answer_output import NodeAnswerOutput
from app.query_process.agent.nodes.node_item_name_confirm import NodeItemNameConfirm
from app.query_process.agent.nodes.node_rerank import NodeRerank
from app.query_process.agent.nodes.node_rrf import NodeRrf
from app.query_process.agent.nodes.node_search_embedding import NodeSearchEmbedding
from app.query_process.agent.nodes.node_search_embedding_hyde import NodeSearchEmbeddingHyde
from app.query_process.agent.nodes.node_web_search_mcp import NodeWebSearchMcp
from app.query_process.agent.state import QueryState

# 初始化环境变量：必须在配置读取前执行，确保后续节点能获取到环境变量中的配置信息
# override：.env环境变量可以覆盖系统环境变量，默认False
load_dotenv(override=True)


class QueryWorkflow:
    """
    知识库查询工作流类
    封装LangGraph工作流的构建、编译、执行逻辑，支持自定义配置和多实例运行
    """

    def __init__(self):
        """初始化工作流：创建状态图、注册节点、定义路由规则"""
        # 1. 初始化LangGraph状态图
        self._workflow = StateGraph(QueryState)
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
        self._node_item_name_confirm = NodeItemNameConfirm()
        self._node_search_embedding = NodeSearchEmbedding()
        self._node_search_embedding_hyde = NodeSearchEmbeddingHyde()
        self._node_web_search_mcp = NodeWebSearchMcp()
        self._node_rrf = NodeRrf()
        self._node_rerank = NodeRerank()
        self._node_answer_output = NodeAnswerOutput()

    def _register_nodes(self):
        """注册所有节点到工作流（私有方法，统一管理节点注册）"""
        # 节点标识与实例属性名保持一致，便于维护
        self._workflow.add_node(self._node_item_name_confirm.name, self._node_item_name_confirm)
        # 虚拟节点：多路搜索分叉点（状态不变）
        self._workflow.add_node("node_multi_search", lambda x: x)
        self._workflow.add_node(self._node_search_embedding.name, self._node_search_embedding)
        self._workflow.add_node(self._node_search_embedding_hyde.name, self._node_search_embedding_hyde)
        self._workflow.add_node(self._node_web_search_mcp.name, self._node_web_search_mcp)
        # 虚拟节点：多路搜索合并点
        self._workflow.add_node("node_join", lambda x: {})
        self._workflow.add_node(self._node_rrf.name, self._node_rrf)
        self._workflow.add_node(self._node_rerank.name, self._node_rerank)
        self._workflow.add_node(self._node_answer_output.name, self._node_answer_output)

        # 虚拟节点的作用：作为流程的「分叉 / 合并中转站」，解决多分支流程的组织问题，本身无业务逻辑；
        # lambda x:x 含义：接收 state 并原样返回，是最轻便的 “无逻辑传递” 方式；
        # 普通函数替换：定义 def 函数名(state): return state 即可完全等价，优势是易扩展、易调试；

    def _route_after_item_name_confirm(self, state: QueryState) -> str:
        """主体名称确认后的条件路由函数"""
        if state.get("answer"):
            """
            这主要发生在 node_item_name_confirm 节点无法直接确定唯一的商品型号，从而需要“反问用户”或“拒绝回答”的场景。
            具体来说，有以下两种情况会导致 state 中直接出现 answer ，从而跳过后续的检索流程，直接输出：
            1. 多选一（反问用户） ：
            - 场景 ：用户问得太模糊（比如“华为P60”），系统发现数据库里有“华为P60 128G”和“华为P60 Art”两个型号，且置信度都不足以直接确认。
            - 处理 ：节点会生成一条反问句作为 answer ，例如：“您是想问以下哪个产品：华为P60 128G、华为P60 Art？请明确一下型号。”
            - 结果 ：此时不需要再去检索文档了，直接把这句话发给用户让他选。
            2. 查无此人（拒绝回答） ：
            - 场景 ：用户问了一个系统里压根没有的商品（比如“小米15”，但库里只有华为的数据），或者评分过低（<0.6）。
            - 处理 ：节点会生成一条拒绝句作为 answer ，例如：“抱歉，未找到相关产品，请提供准确型号以便我为您查询。”
            - 结果 ：同样不需要后续检索，直接结束流程。
            """
            return self._node_answer_output.name
            # 否则继续搜索流程
        return "node_multi_search"

    def _setup_routes(self):
        """设置工作流路由规则（私有方法，封装边的定义）"""
        # 设置入口节点
        self._workflow.set_entry_point(self._node_item_name_confirm.name)

        # 2、注册条件路由边
        self._workflow.add_conditional_edges(
            self._node_item_name_confirm.name,
            self._route_after_item_name_confirm,
            {
                self._node_answer_output.name: self._node_answer_output.name,
                "node_multi_search": "node_multi_search"
            }
        )

        # 3. 并发执行搜索
        self._workflow.add_edge("node_multi_search", self._node_search_embedding.name)
        self._workflow.add_edge("node_multi_search", self._node_search_embedding_hyde.name)
        self._workflow.add_edge("node_multi_search", self._node_web_search_mcp.name)

        # 4. 多路搜索结果合并
        self._workflow.add_edge(self._node_search_embedding.name, "node_join")
        self._workflow.add_edge(self._node_search_embedding_hyde.name, "node_join")
        self._workflow.add_edge(self._node_web_search_mcp.name, "node_join")

        # 5. 合并 -> 排序 -> 重排 -> 生成 -> 结束
        self._workflow.add_edge("node_join", self._node_rrf.name)
        self._workflow.add_edge(self._node_rrf.name, self._node_rerank.name)
        self._workflow.add_edge(self._node_rerank.name, self._node_answer_output.name)
        self._workflow.add_edge(self._node_answer_output.name, END)

    def compile(self):
        """编译工作流（公开方法，支持手动触发编译）"""
        if not self._compiled_app:
            self._compiled_app = self._workflow.compile()
        return self._compiled_app

    def run(self, initial_state: QueryState, stream: bool = False) -> QueryState:
        """
        统一执行入口，支持切换invoke/stream
        :param initial_state:  初始状态对象
        :param stream: 是否是流式输出
        :return: 执行完成后的状态对象
        """
        if not self._compiled_app:
            self.compile()
        if stream:
            for _ in self._compiled_app.stream(initial_state):
                pass
        else:
            return self._compiled_app.invoke(initial_state)

    def draw_graph(self) -> None:
        """绘制图结构"""
        if not self._compiled_app:
            self.compile()
        self._compiled_app.get_graph().print_ascii()

    @classmethod
    def create_and_run(cls, initial_state: QueryState, stream: bool = False):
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
