"""S14 的传输无关 MCP Client 边界。"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from coding_agent.mcp_runtime.errors import MCPValidationError
from coding_agent.mcp_runtime.models import MCPToolDefinition

MCPToolHandler = Callable[..., Any]


@dataclass(frozen=True, slots=True)
class MCPCallResult:
    """统一承载 MCP 工具结果，供 Host 转换成 tool_result。"""

    content: str
    is_error: bool = False


class MCPClient:
    """
    保存一个已连接 Server 的发现结果和调用 Handler。

    S14 使用内存实现讲清 ``tools/list`` 与 ``tools/call``；
    后续接入官方 MCP SDK 时，只替换本类的传输适配器。
    """

    def __init__(self, server_name: str) -> None:
        if not isinstance(server_name, str) or not server_name.strip():
            raise MCPValidationError("MCP Server 名称必须是非空字符串")
        self.server_name = server_name
        self._tools: dict[str, MCPToolDefinition] = {}
        self._handlers: dict[str, MCPToolHandler] = {}

    @property
    def tools(self) -> tuple[MCPToolDefinition, ...]:
        """返回当前 Server 已发现的工具快照。"""

        return tuple(self._tools.values())

    def register(
        self,
        *,
        tool_defs: list[MCPToolDefinition],
        handlers: dict[str, MCPToolHandler],
    ) -> None:
        """注册内存 Server 的工具列表和调用处理器。"""

        for tool in tool_defs:
            if tool.name in self._tools:
                raise MCPValidationError(
                    f"MCP Server {self.server_name!r} 重复暴露工具：{tool.name!r}"
                )
            handler = handlers.get(tool.name)
            if handler is None or not callable(handler):
                raise MCPValidationError(
                    f"MCP Tool {tool.name!r} 缺少可调用 Handler"
                )
            self._tools[tool.name] = tool
            self._handlers[tool.name] = handler

    def call_tool(
        self,
        name: str,
        arguments: dict[str, Any],
    ) -> MCPCallResult:
        """调用原始 Server 工具，并把错误留在工具边界。"""

        handler = self._handlers.get(name)
        if handler is None:
            return MCPCallResult(
                content=f"MCP error: unknown tool {name!r}",
                is_error=True,
            )
        if not isinstance(arguments, dict):
            return MCPCallResult(
                content="MCP error: tool arguments 必须是对象",
                is_error=True,
            )

        try:
            raw_result = handler(**arguments)
            if isinstance(raw_result, str):
                content = raw_result
            else:
                content = json.dumps(
                    raw_result,
                    ensure_ascii=False,
                    default=str,
                )
            return MCPCallResult(content=content)
        except Exception as error:  # noqa: BLE001 - 外部 Server 错误必须回到模型边界
            return MCPCallResult(
                content=f"MCP error: {type(error).__name__}: {error}",
                is_error=True,
            )
