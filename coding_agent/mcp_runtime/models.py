"""MCP 工具发现结果的内部稳定模型。"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from coding_agent.mcp_runtime.errors import MCPValidationError


@dataclass(frozen=True, slots=True)
class MCPToolDefinition:
    """Server 通过 ``tools/list`` 暴露的单个工具定义。"""

    name: str
    description: str = ""
    input_schema: dict[str, Any] = field(default_factory=dict)
    annotations: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise MCPValidationError("MCP Tool name 必须是非空字符串")
        if not isinstance(self.description, str):
            raise MCPValidationError("MCP Tool description 必须是字符串")
        if not isinstance(self.input_schema, dict):
            raise MCPValidationError("MCP Tool input_schema 必须是对象")
        if self.input_schema.get("type", "object") != "object":
            raise MCPValidationError("MCP Tool input_schema 必须是 object")
        if not isinstance(self.annotations, dict):
            raise MCPValidationError("MCP Tool annotations 必须是对象")

    def to_model_schema(self, model_name: str) -> dict[str, Any]:
        """转换成 Anthropic Tool Schema，避免暴露 Server 原始名称。"""

        return {
            "name": model_name,
            "description": self.description,
            "input_schema": dict(self.input_schema),
        }
