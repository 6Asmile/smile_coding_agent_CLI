from coding_agent.agent_loop import (
    enforce_user_prompt_hooks,
    evaluate_stop_hooks,
)
from coding_agent.hooks import (
    MAX_USER_PROMPT_CHARS,
    HookEvent,
    HookRegistry,
    HookResult,
    StopContext,
    create_default_hook_registry,
)


def verify_valid_prompt_is_allowed() -> None:
    """正常用户任务应当通过入口 Hook。"""

    registry = create_default_hook_registry()

    enforce_user_prompt_hooks(
        user_query="请读取 hello.py 并说明函数用途。",
        hook_registry=registry,
    )

    print("[PASS] 正常用户任务通过入口 Hook")


def verify_empty_prompt_is_rejected() -> None:
    """空任务必须在模型调用前被拒绝。"""

    registry = create_default_hook_registry()

    try:
        enforce_user_prompt_hooks(
            user_query="   ",
            hook_registry=registry,
        )
    except ValueError as error:
        assert "用户任务不能为空" in str(error)
    else:
        raise AssertionError(
            "空任务不应该进入模型循环"
        )

    print("[PASS] 空任务被 UserPromptSubmit Hook 拒绝")


def verify_oversized_prompt_is_rejected() -> None:
    """异常巨大的任务必须在入口处被拒绝。"""

    registry = create_default_hook_registry()

    oversized_prompt = "x" * (
        MAX_USER_PROMPT_CHARS + 1
    )

    try:
        enforce_user_prompt_hooks(
            user_query=oversized_prompt,
            hook_registry=registry,
        )
    except ValueError as error:
        assert "超过最大长度" in str(error)
    else:
        raise AssertionError(
            "超大任务不应该进入模型循环"
        )

    print("[PASS] 超大任务被 UserPromptSubmit Hook 拒绝")


def verify_default_stop_is_allowed() -> None:
    """默认 Stop Hook 只审计，不阻止结束。"""

    registry = create_default_hook_registry()

    result = evaluate_stop_hooks(
        final_text="任务已经完成。",
        agent_round=3,
        hook_registry=registry,
    )

    assert result.blocked is False

    print("[PASS] 默认 Stop Hook 允许结束")


def verify_stop_can_force_continuation() -> None:
    """控制型 Stop Hook 可以拒绝模型过早结束。"""

    registry = HookRegistry()
    received_contexts: list[StopContext] = []

    def require_more_work(
        context: StopContext,
    ) -> HookResult:
        received_contexts.append(context)

        return HookResult(
            blocked=True,
            reason="测试要求仍未完成",
        )

    registry.register(
        HookEvent.STOP,
        require_more_work,
    )

    result = evaluate_stop_hooks(
        final_text="我认为已经完成。",
        agent_round=2,
        hook_registry=registry,
    )

    assert result.blocked is True
    assert result.reason == "测试要求仍未完成"
    assert len(received_contexts) == 1
    assert received_contexts[0].agent_round == 2
    assert received_contexts[0].forced is False
    assert (
        received_contexts[0].final_text
        == "我认为已经完成。"
    )

    print("[PASS] Stop Hook 可以拒绝过早结束")


def main() -> None:
    """离线验证 Agent 生命周期 Hooks。"""

    verify_valid_prompt_is_allowed()
    verify_empty_prompt_is_rejected()
    verify_oversized_prompt_is_rejected()
    verify_default_stop_is_allowed()
    verify_stop_can_force_continuation()

    print("\nAgent 生命周期 Hook 离线验证通过")


if __name__ == "__main__":
    main()