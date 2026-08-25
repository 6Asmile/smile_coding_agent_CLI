"""S14 MCP 外部工具发现、动态工具池和 Host 权限测试。"""

import pytest

from coding_agent.mcp_runtime import (
    MCPToolNameCollisionError,
    MCPToolRegistry,
    MCPValidationError,
    create_default_mcp_registry,
)
from coding_agent.mcp_runtime.client import MCPClient
from coding_agent.mcp_runtime.models import MCPToolDefinition
from coding_agent.mcp_runtime.pool import MCPToolPool
from coding_agent.mcp_runtime.registry import MCPHostPolicy
from coding_agent.tool_executor import (
    create_tool_hook_registry,
    execute_tool_with_hooks,
)


def test_connect_discovers_tools_only_after_server_is_connected() -> None:
    registry = create_default_mcp_registry()

    assert registry.assemble_tool_pool().schemas == ()

    message = registry.connect("docs")

    assert "Discovered 2 tools" in message
    names = {
        schema["name"]
        for schema in registry.assemble_tool_pool().schemas
    }
    assert names == {
        "mcp__docs__search",
        "mcp__docs__get_version",
    }

def test_unknown_mcp_server_is_returned_as_tool_error() -> None:
    """未知 Server 必须作为工具错误返回，不能伪装成成功结果。"""

    registry = create_default_mcp_registry()

    hook_registry = create_tool_hook_registry(
        approval_callback=lambda *_args: False,
        mcp_registry=registry,
    )

    result, is_error = execute_tool_with_hooks(
        tool_call_id="call_unknown_mcp",
        tool_name="connect_mcp",
        tool_input={"name": "missing"},
        agent_round=1,
        hook_registry=hook_registry,
        mcp_registry=registry,
    )

    assert is_error is True
    assert "Unknown MCP server" in result

    # 连接失败不能在 Registry 中留下半成功状态。
    assert registry.connected_servers == ()

def test_failed_connection_does_not_pollute_registry() -> None:
    """工具名称碰撞导致连接失败时，Registry 必须保持原状态。"""

    first_client = MCPClient("docs.one")
    first_client.register(
        tool_defs=[
            MCPToolDefinition(
                name="get.version",
                input_schema={"type": "object"},
            )
        ],
        handlers={
            "get.version": lambda: "first",
        },
    )

    second_client = MCPClient("docs_one")
    second_client.register(
        tool_defs=[
            MCPToolDefinition(
                name="get_version",
                input_schema={"type": "object"},
            )
        ],
        handlers={
            "get_version": lambda: "second",
        },
    )

    registry = MCPToolRegistry()

    registry.register_factory(
        "docs.one",
        lambda: first_client,
    )
    registry.register_factory(
        "docs_one",
        lambda: second_client,
    )

    registry.connect("docs.one")

    with pytest.raises(MCPToolNameCollisionError):
        registry.connect("docs_one")

    # 第二次连接失败后，只保留第一个成功连接的 Server。
    assert registry.connected_servers == (
        "docs.one",
    )

    # 已有工具池仍然可以正常组装，没有被失败连接污染。
    tool_names = {
        schema["name"]
        for schema in registry.assemble_tool_pool().schemas
    }

    assert tool_names == {
        "mcp__docs_one__get_version",
    }

def test_mcp_call_result_is_converted_to_model_text() -> None:
    registry = create_default_mcp_registry()
    registry.connect("docs")

    content, is_error = registry.call_model_tool(
        "mcp__docs__search",
        {"query": "agent hooks"},
    )

    assert is_error is False
    assert "agent hooks" in content


def test_mcp_tool_error_stays_at_tool_boundary() -> None:
    client = MCPClient("broken")
    client.register(
        tool_defs=[
            MCPToolDefinition(
                name="explode",
                input_schema={"type": "object"},
            )
        ],
        handlers={"explode": lambda: (_ for _ in ()).throw(RuntimeError("供应商失败"))},
    )

    result = client.call_tool("explode", {})

    assert result.is_error is True
    assert "供应商失败" in result.content


def test_normalized_tool_name_collision_is_rejected() -> None:
    first = MCPClient("docs.one")
    first.register(
        tool_defs=[
            MCPToolDefinition(
                name="get.version",
                input_schema={"type": "object"},
            )
        ],
        handlers={"get.version": lambda: "first"},
    )
    second = MCPClient("docs_one")
    second.register(
        tool_defs=[
            MCPToolDefinition(
                name="get_version",
                input_schema={"type": "object"},
            )
        ],
        handlers={"get_version": lambda: "second"},
    )

    with pytest.raises(MCPToolNameCollisionError):
        MCPToolPool(
            {
                "docs.one": first,
                "docs_one": second,
            }
        )


def test_host_policy_is_independent_from_server_annotations() -> None:
    registry = create_default_mcp_registry()
    registry.connect("deploy")

    assert registry.permission_for("mcp__deploy__status") == (
        MCPHostPolicy.ALLOW.value
    )
    assert registry.permission_for("mcp__deploy__trigger") == (
        MCPHostPolicy.ASK.value
    )


def test_connect_tool_and_external_tool_use_the_existing_hook_chain() -> None:
    registry = create_default_mcp_registry()
    hook_registry = create_tool_hook_registry(
        approval_callback=lambda *_args: False,
        mcp_registry=registry,
    )

    connect_result, connect_error = execute_tool_with_hooks(
        tool_call_id="call_connect_mcp",
        tool_name="connect_mcp",
        tool_input={"name": "docs"},
        agent_round=1,
        hook_registry=hook_registry,
        mcp_registry=registry,
    )
    search_result, search_error = execute_tool_with_hooks(
        tool_call_id="call_mcp_search",
        tool_name="mcp__docs__search",
        tool_input={"query": "hooks"},
        agent_round=2,
        hook_registry=hook_registry,
        mcp_registry=registry,
    )
    deploy_connect_result = registry.connect("deploy")
    deploy_result, deploy_error = execute_tool_with_hooks(
        tool_call_id="call_mcp_trigger",
        tool_name="mcp__deploy__trigger",
        tool_input={"service": "web"},
        agent_round=3,
        hook_registry=hook_registry,
        mcp_registry=registry,
    )

    assert connect_error is False
    assert "Discovered 2 tools" in connect_result
    assert search_error is False
    assert "hooks" in search_result
    assert "Discovered 2 tools" in deploy_connect_result
    assert deploy_error is True
    assert "用户拒绝执行工具" in deploy_result


def test_invalid_mcp_tool_definition_is_rejected() -> None:
    with pytest.raises(MCPValidationError):
        MCPToolDefinition(
            name="search",
            input_schema={"type": "array"},
        )
