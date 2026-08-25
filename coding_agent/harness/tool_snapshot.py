"""S15 Integrated Harness 的单轮工具运行时快照。"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from coding_agent.mcp_runtime import (
    MCPToolPool,
    MCPToolRegistry,
)


@dataclass(frozen=True, slots=True)
class ToolRuntimeSnapshot:
    """
    保存一次模型轮次可见且可执行的完整工具集合。

    快照在每轮模型调用前创建，并在该轮工具执行结束前保持不变。
    这样可以保证：

    1. 模型看到的工具 Schema 与执行器使用的工具来源一致；
    2. 当前轮不会因为 MCP Registry 后续变化而产生能力漂移；
    3. connect_mcp 新发现的工具只会在下一轮进入新快照；
    4. 日志和测试可以明确还原某一轮的工具能力。
    """

    # 当前轮传给模型的完整工具 Schema。
    model_schemas: tuple[dict[str, Any], ...]

    # 当前轮内置工具名称集合。
    built_in_tool_names: frozenset[str]

    # 当前轮动态 MCP 工具名称集合。
    mcp_tool_names: frozenset[str]

    # 当前轮执行 MCP 工具时必须使用的 Tool Pool。
    #
    # 这里保存的是本轮快照，不允许执行阶段重新从 Registry 组装。
    mcp_tool_pool: MCPToolPool

    @property
    def tool_names(self) -> frozenset[str]:
        """返回当前轮全部可见工具名称。"""

        return self.built_in_tool_names | self.mcp_tool_names

    def contains(self, tool_name: str) -> bool:
        """判断某个工具是否存在于当前轮快照中。"""

        return tool_name in self.tool_names

    def is_mcp_tool(self, tool_name: str) -> bool:
        """判断某个工具是否来自动态 MCP Server。"""

        return tool_name in self.mcp_tool_names

    def to_model_tools(self) -> list[dict[str, Any]]:
        """
        返回适合传给模型客户端的工具 Schema 列表。

        快照内部使用 tuple 表达结构固定；
        模型 SDK 通常要求 list，因此在调用边界转换。
        """

        return list(self.model_schemas)


def build_tool_runtime_snapshot(
    *,
    built_in_schemas: Sequence[dict[str, Any]],
    mcp_registry: MCPToolRegistry,
) -> ToolRuntimeSnapshot:
    """
    根据内置工具和当前 MCP Registry 构造单轮工具快照。

    connect_mcp 成功后，Registry 会发生变化；
    但已经构造好的快照不会变化，新工具只在下一轮构造快照时可见。
    """

    # MCPToolPool 本身就是当前已连接 Server 的只读视图。
    mcp_tool_pool = mcp_registry.assemble_tool_pool()

    built_in_schema_snapshot = tuple(built_in_schemas)
    mcp_schema_snapshot = tuple(mcp_tool_pool.schemas)

    built_in_tool_names = _extract_tool_names(
        built_in_schema_snapshot,
        source="内置工具",
    )
    mcp_tool_names = _extract_tool_names(
        mcp_schema_snapshot,
        source="MCP 工具",
    )

    # 即使 MCP 命名规则通常带有 mcp__ 前缀，
    # Harness 仍必须显式检查跨来源工具名称碰撞。
    duplicated_names = built_in_tool_names & mcp_tool_names

    if duplicated_names:
        duplicated_text = "、".join(sorted(duplicated_names))
        raise ValueError(f"内置工具和 MCP 工具名称发生冲突：{duplicated_text}")

    return ToolRuntimeSnapshot(
        model_schemas=(
            *built_in_schema_snapshot,
            *mcp_schema_snapshot,
        ),
        built_in_tool_names=built_in_tool_names,
        mcp_tool_names=mcp_tool_names,
        mcp_tool_pool=mcp_tool_pool,
    )


def _extract_tool_names(
    schemas: Sequence[dict[str, Any]],
    *,
    source: str,
) -> frozenset[str]:
    """提取并校验一组模型工具 Schema 中的工具名称。"""

    names: set[str] = set()

    for schema in schemas:
        tool_name = schema.get("name")

        if not isinstance(tool_name, str) or not tool_name.strip():
            raise ValueError(f"{source}存在无效工具名称")

        normalized_name = tool_name.strip()

        if normalized_name in names:
            raise ValueError(f"{source}存在重复工具名称：{normalized_name}")

        names.add(normalized_name)

    return frozenset(names)
