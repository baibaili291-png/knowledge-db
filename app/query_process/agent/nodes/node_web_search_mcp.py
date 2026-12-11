import asyncio
import json

from agents.mcp import MCPServerStreamableHttp
from mcp.types import CallToolResult

from app.conf.bailian_mcp_config import mcp_config
from app.core.logger import logger
from app.query_process.agent.node_base import NodeBase
from app.query_process.agent.state import QueryState


class NodeWebSearchMcp(NodeBase):
    """
    节点功能，调用外部搜索引擎补充信息
    """

    # 覆盖基类的 name 属性，标识节点名称
    name: str = "node_web_search_mcp"

    def process(self, state: QueryState) -> QueryState:
        """
        MCP网络搜索节点
        :param state: 工作流状态对象
        :return: 更新后的状态对象
        """
        if not state.get("web_only"):
            return {"web_search_docs": []}
        logger.info("开始进行MCP网络搜索")
        docs = []

        rewritten_query = state.get("rewritten_query")
        if rewritten_query:
            try:
                # 调用工具进行网络搜索
                result = asyncio.run(self._mcp_call(rewritten_query))
                # 清洗数据
                if result:
                    pages = json.loads(result.content[0].text).get("pages") or []
                    # 统一输出结构化结果，供后续节点（重排序、大模型生成）使用：{title, url, snippet}
                    for page in pages:
                        title = (page.get("title") or "").strip()
                        url = (page.get("url") or "").strip()
                        snippet = (page.get("snippet") or "").strip()
                        # 剔除snippet为空的无效结果
                        if not snippet:
                            continue
                        docs.append({"title": title, "url": url, "snippet": snippet})
            except Exception as e:
                # MCP联网搜索是增益环节，失败时降级返回空结果，不中断主链路
                logger.warning(f"MCP网络搜索失败，降级返回空结果：{str(e)}")
                docs = []

        logger.info(f"MCP网络搜索结束，返回结果：{docs}")
        return {"web_search_docs": docs}

    async def _mcp_call(self, rewritten_query: str) -> CallToolResult | None:
        search_mcp = MCPServerStreamableHttp(
            name="search_mcp",
            params={
                "url": mcp_config.mcp_base_url,
                "headers": {"Authorization": f"Bearer {mcp_config.api_key}"},
                "timeout": 10,
            },
            cache_tools_list=True,
            max_retry_attempts=3,
        )

        try:
            await search_mcp.connect()
            result = await search_mcp.call_tool(
                tool_name="bailian_web_search",
                arguments={"query": rewritten_query, "count": 5},
            )
            return result
        finally:
            await search_mcp.cleanup()
