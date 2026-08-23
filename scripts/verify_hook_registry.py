from coding_agent.hooks import (
    HookEvent,
    HookRegistry,
    HookResult,
    ToolCallContext,
)
from coding_agent.tool_executor import (
    execute_tool_with_hooks,
)


def verify_registration_order() -> None:
    """验证 Handler 按注册顺序运行。"""

    registry = HookRegistry()
    called_handlers: list[str] = []

    def first_handler(
        _context: ToolCallContext,
    ) -> None:
        called_handlers.append("first")

    def second_handler(
        _context: ToolCallContext,
    ) -> None:
        called_handlers.append("second")

    registry.register(
        HookEvent.PRE_TOOL_USE,
        first_handler,
    )
    registry.register(
        HookEvent.PRE_TOOL_USE,
        second_handler,
    )

    result = registry.trigger(
        HookEvent.PRE_TOOL_USE,
        ToolCallContext(
            tool_call_id="test-order",
            tool_name="list_files",
            tool_input={},
            agent_round=1,
        ),
    )

    assert result.blocked is False
    assert called_handlers == [
        "first",
        "second",
    ]

    print("[PASS] Hook 按注册顺序执行")


def verify_blocking_short_circuit() -> None:
    """验证 blocked=True 会中止后续 Hook。"""

    registry = HookRegistry()
    called_handlers: list[str] = []

    def blocking_handler(
        _context: ToolCallContext,
    ) -> HookResult:
        called_handlers.append("blocking")

        return HookResult(
            blocked=True,
            reason="测试拒绝",
        )

    def should_not_run(
        _context: ToolCallContext,
    ) -> None:
        called_handlers.append("unexpected")

    registry.register(
        HookEvent.PRE_TOOL_USE,
        blocking_handler,
    )
    registry.register(
        HookEvent.PRE_TOOL_USE,
        should_not_run,
    )

    result = registry.trigger(
        HookEvent.PRE_TOOL_USE,
        ToolCallContext(
            tool_call_id="test-block",
            tool_name="list_files",
            tool_input={},
            agent_round=1,
        ),
    )

    assert result.blocked is True
    assert result.reason == "测试拒绝"
    assert called_handlers == ["blocking"]

    print("[PASS] blocked=True 会短路后续 Hook")


def verify_executor_can_be_blocked() -> None:
    """验证 PreToolUse Hook 能在 Handler 前拒绝工具。"""

    registry = HookRegistry()

    def reject_list_files(
        context: ToolCallContext,
    ) -> HookResult | None:
        if context.tool_name != "list_files":
            return None

        return HookResult(
            blocked=True,
            reason="测试环境禁止列出文件",
        )

    registry.register(
        HookEvent.PRE_TOOL_USE,
        reject_list_files,
    )

    result, is_error = execute_tool_with_hooks(
        tool_call_id="test-executor-block",
        tool_name="list_files",
        tool_input={},
        agent_round=1,
        hook_registry=registry,
    )

    assert is_error is True
    assert result == "测试环境禁止列出文件"

    print("[PASS] PreToolUse Hook 可以阻止真实 Handler")


def main() -> None:
    """运行 Hook Registry 的离线验证。"""

    verify_registration_order()
    verify_blocking_short_circuit()
    verify_executor_can_be_blocked()

    print("\nHook Registry 离线验证通过")


if __name__ == "__main__":
    main()