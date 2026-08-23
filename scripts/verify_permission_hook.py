from coding_agent.hooks import ToolCallContext
from coding_agent.permissions import PermissionHook
from coding_agent.tool_executor import (
    execute_tool_with_hooks,
)


def create_context(
    *,
    tool_name: str,
    tool_input: dict[str, object],
) -> ToolCallContext:
    """创建权限 Hook 测试使用的工具上下文。"""

    return ToolCallContext(
        tool_call_id=f"permission-{tool_name}",
        tool_name=tool_name,
        tool_input=tool_input,
        agent_round=1,
    )


def verify_read_only_tool_is_allowed() -> None:
    """只读工具不需要人工审批。"""

    hook = PermissionHook(
        approval_callback=None,
    )

    result = hook.before_tool(
        create_context(
            tool_name="read_file",
            tool_input={"path": "hello.py"},
        )
    )

    assert result is None

    print("[PASS] 只读工具自动放行")


def verify_write_requires_approval() -> None:
    """没有审批入口时，写操作必须被拒绝。"""

    hook = PermissionHook(
        approval_callback=None,
    )

    result = hook.before_tool(
        create_context(
            tool_name="write_file",
            tool_input={
                "path": "should-not-exist.md",
                "content": "禁止写入",
            },
        )
    )

    assert result is not None
    assert result.blocked is True
    assert "需要人工审批" in result.reason

    print("[PASS] 无审批入口时写操作被拒绝")


def verify_user_can_approve_write() -> None:
    """用户批准后 PermissionHook 应当放行。"""

    approval_calls: list[str] = []

    def approve(
        tool_name: str,
        _tool_input: dict[str, object],
        _reason: str,
    ) -> bool:
        approval_calls.append(tool_name)
        return True

    hook = PermissionHook(
        approval_callback=approve,
    )

    result = hook.before_tool(
        create_context(
            tool_name="write_file",
            tool_input={
                "path": "approved.md",
                "content": "仅验证权限，不实际执行",
            },
        )
    )

    assert result is None
    assert approval_calls == ["write_file"]

    print("[PASS] 用户批准后 PermissionHook 放行")


def verify_user_rejection_blocks_executor() -> None:
    """用户拒绝后，真实写文件 Handler 不应执行。"""

    def reject(
        _tool_name: str,
        _tool_input: dict[str, object],
        _reason: str,
    ) -> bool:
        return False

    result, is_error = execute_tool_with_hooks(
        tool_call_id="reject-write",
        tool_name="write_file",
        tool_input={
            "path": "permission-rejected.md",
            "content": "这个文件不应该被创建",
        },
        agent_round=1,
        approval_callback=reject,
    )

    assert is_error is True
    assert result == "用户拒绝执行工具：write_file"

    print("[PASS] 用户拒绝后真实 Handler 没有执行")


def verify_unknown_tool_is_denied() -> None:
    """没有权限规则的新工具必须默认拒绝。"""

    hook = PermissionHook(
        approval_callback=None,
    )

    result = hook.before_tool(
        create_context(
            tool_name="dangerous_unknown_tool",
            tool_input={},
        )
    )

    assert result is not None
    assert result.blocked is True
    assert "权限策略拒绝" in result.reason
    assert "未注册权限规则" in result.reason

    print("[PASS] 未知工具默认拒绝")


def main() -> None:
    """离线验证 PermissionHook。"""

    verify_read_only_tool_is_allowed()
    verify_write_requires_approval()
    verify_user_can_approve_write()
    verify_user_rejection_blocks_executor()
    verify_unknown_tool_is_denied()

    print("\nPermissionHook 离线验证通过")


if __name__ == "__main__":
    main()