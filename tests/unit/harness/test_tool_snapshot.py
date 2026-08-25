"""S15 单轮工具快照的行为契约。"""

from dataclasses import FrozenInstanceError

import pytest

from coding_agent.harness import build_tool_runtime_snapshot
from coding_agent.mcp_runtime import create_default_mcp_registry

BUILT_IN_TOOLS = [
    {
        "name": "read_file",
        "description": "读取文件",
        "input_schema": {"type": "object", "properties": {}},
    },
    {
        "name": "connect_mcp",
        "description": "连接 MCP",
        "input_schema": {"type": "object", "properties": {}},
    },
]


def test_snapshot_contains_only_builtins_before_connect() -> None:
    registry = create_default_mcp_registry()

    snapshot = build_tool_runtime_snapshot(
        built_in_schemas=BUILT_IN_TOOLS,
        mcp_registry=registry,
    )

    assert snapshot.built_in_tool_names == {
        "read_file",
        "connect_mcp",
    }
    assert snapshot.mcp_tool_names == frozenset()
    assert snapshot.contains("read_file")
    assert not snapshot.contains("mcp__docs__search")


def test_new_connection_only_appears_in_next_snapshot() -> None:
    registry = create_default_mcp_registry()
    before = build_tool_runtime_snapshot(
        built_in_schemas=BUILT_IN_TOOLS,
        mcp_registry=registry,
    )

    registry.connect("docs")
    after = build_tool_runtime_snapshot(
        built_in_schemas=BUILT_IN_TOOLS,
        mcp_registry=registry,
    )

    assert not before.contains("mcp__docs__search")
    assert after.contains("mcp__docs__search")
    assert after.contains("mcp__docs__get_version")
    assert len(after.to_model_tools()) == len(BUILT_IN_TOOLS) + 2


def test_snapshot_mcp_pool_executes_the_same_visible_tool() -> None:
    registry = create_default_mcp_registry()
    registry.connect("docs")
    snapshot = build_tool_runtime_snapshot(
        built_in_schemas=BUILT_IN_TOOLS,
        mcp_registry=registry,
    )

    result = snapshot.mcp_tool_pool.call_tool(
        "mcp__docs__search",
        {"query": "snapshot"},
    )

    assert result.is_error is False
    assert "snapshot" in result.content


@pytest.mark.parametrize(
    "schemas",
    [
        [{"description": "missing name"}],
        [{"name": "   "}],
        [{"name": "same"}, {"name": "same"}],
    ],
)
def test_invalid_or_duplicate_builtin_names_are_rejected(schemas) -> None:
    with pytest.raises(ValueError):
        build_tool_runtime_snapshot(
            built_in_schemas=schemas,
            mcp_registry=create_default_mcp_registry(),
        )


def test_builtin_and_mcp_name_collision_is_rejected() -> None:
    registry = create_default_mcp_registry()
    registry.connect("docs")

    with pytest.raises(ValueError, match="名称发生冲突"):
        build_tool_runtime_snapshot(
            built_in_schemas=[{"name": "mcp__docs__search"}],
            mcp_registry=registry,
        )


def test_snapshot_fields_cannot_be_replaced() -> None:
    snapshot = build_tool_runtime_snapshot(
        built_in_schemas=BUILT_IN_TOOLS,
        mcp_registry=create_default_mcp_registry(),
    )

    with pytest.raises(FrozenInstanceError):
        snapshot.mcp_tool_names = frozenset()  # type: ignore[misc]
