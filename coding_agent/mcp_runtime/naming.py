"""MCP Server 与 Tool 的模型可见名称规则。"""

from __future__ import annotations

import re

from coding_agent.mcp_runtime.errors import MCPValidationError

MAX_MODEL_TOOL_NAME_CHARS = 64
_DISALLOWED_MODEL_TOOL_NAME_CHARS = re.compile(r"[^A-Za-z0-9_-]")


def normalize_mcp_name(
    name: object,
    *,
    field_name: str,
) -> str:
    """把外部名称转换为可以交给模型的名称片段。"""

    if not isinstance(name, str):
        raise MCPValidationError(f"{field_name} 必须是字符串")

    stripped = name.strip()
    if not stripped:
        raise MCPValidationError(f"{field_name} 不能为空")

    normalized = _DISALLOWED_MODEL_TOOL_NAME_CHARS.sub("_", stripped)
    if not normalized:
        raise MCPValidationError(f"{field_name} 规范化后不能为空")

    return normalized


def build_mcp_tool_name(
    *,
    server_name: object,
    tool_name: object,
) -> str:
    """构造 ``mcp__{server}__{tool}`` 形式的模型工具名。"""

    normalized_server = normalize_mcp_name(
        server_name,
        field_name="MCP Server 名称",
    )
    normalized_tool = normalize_mcp_name(
        tool_name,
        field_name="MCP Tool 名称",
    )
    model_tool_name = f"mcp__{normalized_server}__{normalized_tool}"

    if len(model_tool_name) > MAX_MODEL_TOOL_NAME_CHARS:
        raise MCPValidationError(
            "MCP 模型工具名长度超过上限："
            f"{len(model_tool_name)} > {MAX_MODEL_TOOL_NAME_CHARS}；"
            f"name={model_tool_name!r}"
        )

    return model_tool_name
