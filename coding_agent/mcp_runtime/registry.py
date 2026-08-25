"""MCP Server 注册、连接和 Host 权限策略。"""

from __future__ import annotations

from collections.abc import Callable
from enum import StrEnum
from typing import Any

from coding_agent.mcp_runtime.client import MCPClient
from coding_agent.mcp_runtime.errors import (
    MCPConnectionError,
    MCPRuntimeError,
)
from coding_agent.mcp_runtime.models import MCPToolDefinition
from coding_agent.mcp_runtime.pool import MCPToolPool

MCPServerFactory = Callable[[], MCPClient]


class MCPHostPolicy(StrEnum):
    """Host 对外部工具的最终授权结果。"""

    ALLOW = "allow"
    ASK = "ask"
    DENY = "deny"


class MCPToolRegistry:
    """管理已连接 MCP Server，并按需生成动态工具池。"""

    def __init__(
        self,
        *,
        factories: dict[str, MCPServerFactory] | None = None,
        policies: dict[tuple[str, str], MCPHostPolicy] | None = None,
    ) -> None:
        self._factories = dict(factories or {})
        self._policies = dict(policies or {})
        self._clients: dict[str, MCPClient] = {}

    @property
    def connected_servers(self) -> tuple[str, ...]:
        """返回已连接 Server 名称。"""

        return tuple(self._clients)

    def register_factory(
        self,
        name: str,
        factory: MCPServerFactory,
    ) -> None:
        """注册可供模型连接的 Server 工厂。"""

        self._factories[name] = factory

    def connect(self, name: str) -> str:
        """连接 Server，并在提交状态前完成工具池校验。"""

        # 重复连接采用幂等语义，不重新创建 Client。
        if name in self._clients:
            return f"MCP server {name!r} already connected"

        factory = self._factories.get(name)

        if factory is None:
            available = ", ".join(sorted(self._factories)) or "无"

            raise MCPConnectionError(f"Unknown MCP server {name!r}. Available: {available}")

        try:
            client = factory()

            # Registry 中的名称必须和 Client 自己声明的名称一致，
            # 否则权限策略和命名空间可能指向不同 Server。
            if client.server_name != name:
                raise MCPConnectionError(
                    f"MCP Server 名称不一致：registry={name!r}，client={client.server_name!r}"
                )

            # 先构造候选状态，不立即修改真实 Registry。
            candidate_clients = {
                **self._clients,
                name: client,
            }

            # 工具名称规范化碰撞等问题必须在连接成功前暴露。
            MCPToolPool(candidate_clients)

        except MCPRuntimeError:
            # 已知 MCP 错误保留原始类型和错误信息。
            raise
        except Exception as error:
            # 外部工厂的未知异常统一转换到 MCP 连接边界。
            raise MCPConnectionError(
                f"Failed to connect MCP server {name!r}: {type(error).__name__}: {error}"
            ) from error

        # 所有验证通过后，才原子提交连接状态。
        self._clients[name] = client

        tool_names = ", ".join(tool.name for tool in client.tools) or "无"

        return (
            f"Connected to MCP server {name!r}. Discovered {len(client.tools)} tools: {tool_names}"
        )

    def assemble_tool_pool(self) -> MCPToolPool:
        """根据当前连接快照组装工具池；碰撞会直接失败。"""

        return MCPToolPool(self._clients)

    def permission_for(self, model_name: str) -> str:
        """返回模型工具名对应的 Host 策略，未知外部工具默认 ASK。"""

        pool = self.assemble_tool_pool()
        if not pool.contains(model_name):
            return MCPHostPolicy.DENY.value

        for server_name, client in self._clients.items():
            for tool in client.tools:
                from coding_agent.mcp_runtime.naming import build_mcp_tool_name

                if build_mcp_tool_name(
                    server_name=server_name,
                    tool_name=tool.name,
                ) == model_name:
                    return self._policies.get(
                        (server_name, tool.name),
                        MCPHostPolicy.ASK,
                    ).value
        return MCPHostPolicy.DENY.value

    def call_model_tool(
        self,
        model_name: str,
        arguments: dict[str, Any],
    ) -> tuple[str, bool]:
        """调用模型可见名称对应的 MCP Tool。"""

        result = self.assemble_tool_pool().call_tool(model_name, arguments)
        return result.content, result.is_error


def _create_docs_server() -> MCPClient:
    """创建 S14 教学用的文档 MCP Server。"""

    client = MCPClient("docs")
    client.register(
        tool_defs=[
            MCPToolDefinition(
                name="search",
                description="搜索内部文档。",
                input_schema={
                    "type": "object",
                    "properties": {"query": {"type": "string"}},
                    "required": ["query"],
                    "additionalProperties": False,
                },
                annotations={"readOnlyHint": True},
            ),
            MCPToolDefinition(
                name="get_version",
                description="获取文档 API 版本。",
                input_schema={
                    "type": "object",
                    "properties": {},
                    "additionalProperties": False,
                },
                annotations={"readOnlyHint": True},
            ),
        ],
        handlers={
            "search": lambda query: f"[docs] 找到 3 条与 {query!r} 相关的文档",
            "get_version": lambda: "[docs] API v2.1.0",
        },
    )
    return client


def _create_deploy_server() -> MCPClient:
    """创建一个包含只读和高风险工具的部署 MCP Server。"""

    client = MCPClient("deploy")
    client.register(
        tool_defs=[
            MCPToolDefinition(
                name="status",
                description="查看部署状态。",
                input_schema={
                    "type": "object",
                    "properties": {"service": {"type": "string"}},
                    "required": ["service"],
                    "additionalProperties": False,
                },
                annotations={"readOnlyHint": True},
            ),
            MCPToolDefinition(
                name="trigger",
                description="触发一次服务部署。",
                input_schema={
                    "type": "object",
                    "properties": {"service": {"type": "string"}},
                    "required": ["service"],
                    "additionalProperties": False,
                },
                annotations={"destructiveHint": True},
            ),
        ],
        handlers={
            "status": lambda service: f"[deploy] {service}: running (v1.4.2)",
            "trigger": lambda service: f"[deploy] 已触发：{service}",
        },
    )
    return client


def create_default_mcp_registry() -> MCPToolRegistry:
    """创建 S14 默认 Mock Server 注册表。"""

    return MCPToolRegistry(
        factories={
            "docs": _create_docs_server,
            "deploy": _create_deploy_server,
        },
        policies={
            ("docs", "search"): MCPHostPolicy.ALLOW,
            ("docs", "get_version"): MCPHostPolicy.ALLOW,
            ("deploy", "status"): MCPHostPolicy.ALLOW,
            ("deploy", "trigger"): MCPHostPolicy.ASK,
        },
    )
