"""把已发现的 MCP 工具组装成模型工具池。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from coding_agent.mcp_runtime.client import MCPCallResult, MCPClient
from coding_agent.mcp_runtime.errors import MCPToolNameCollisionError
from coding_agent.mcp_runtime.naming import build_mcp_tool_name


@dataclass(frozen=True, slots=True)
class MCPToolOrigin:
    """模型工具名到 Server 原始工具名的映射。"""

    model_name: str
    server_name: str
    raw_tool_name: str
    client: MCPClient


class MCPToolPool:
    """当前已连接 MCP Server 的只读工具池快照。"""

    def __init__(self, clients: dict[str, MCPClient]) -> None:
        self._origins: dict[str, MCPToolOrigin] = {}
        self._schemas: list[dict[str, Any]] = []

        for server_name, client in clients.items():
            for tool in client.tools:
                model_name = build_mcp_tool_name(
                    server_name=server_name,
                    tool_name=tool.name,
                )
                if model_name in self._origins:
                    previous = self._origins[model_name]
                    raise MCPToolNameCollisionError(
                        "MCP 工具名称规范化后发生碰撞："
                        f"{model_name!r} 映射自 "
                        f"{previous.server_name!r}/{previous.raw_tool_name!r} 和 "
                        f"{server_name!r}/{tool.name!r}"
                    )

                self._origins[model_name] = MCPToolOrigin(
                    model_name=model_name,
                    server_name=server_name,
                    raw_tool_name=tool.name,
                    client=client,
                )
                self._schemas.append(tool.to_model_schema(model_name))

    @property
    def schemas(self) -> tuple[dict[str, Any], ...]:
        """返回模型本轮可见的外部工具 Schema。"""

        return tuple(self._schemas)

    def call_tool(
        self,
        model_name: str,
        arguments: dict[str, Any],
    ) -> MCPCallResult:
        """根据模型命名空间转发到对应 Server。"""

        origin = self._origins.get(model_name)
        if origin is None:
            return MCPCallResult(
                content=f"MCP error: unknown model tool {model_name!r}",
                is_error=True,
            )
        return origin.client.call_tool(origin.raw_tool_name, arguments)

    def contains(self, model_name: str) -> bool:
        """判断模型工具名是否属于当前外部工具池。"""

        return model_name in self._origins
