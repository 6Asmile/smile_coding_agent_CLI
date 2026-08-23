from dataclasses import dataclass
from typing import Any

from coding_agent.agent_loop import (
    FINALIZATION_INSTRUCTION,
    MAX_TOOL_ENABLED_ROUNDS,
    generate_finalization_answer,
)
from coding_agent.hooks import (
    HookEvent,
    HookRegistry,
    HookResult,
    StopContext,
)


@dataclass(frozen=True, slots=True)
class FakeTextBlock:
    """模拟模型返回的文本块。"""

    text: str
    type: str = "text"


@dataclass(frozen=True, slots=True)
class FakeResponse:
    """模拟模型响应。"""

    content: list[FakeTextBlock]


class FakeMessagesAPI:
    """记录模型调用参数并返回固定响应。"""

    def __init__(
        self,
        response_text: str,
    ) -> None:
        self.response_text = response_text
        self.calls: list[
            dict[str, Any]
        ] = []

    def create(
        self,
        **kwargs: Any,
    ) -> FakeResponse:
        self.calls.append(kwargs)

        return FakeResponse(
            content=[
                FakeTextBlock(
                    text=self.response_text,
                )
            ]
        )


class FakeClient:
    """模拟只包含 messages API 的模型客户端。"""

    def __init__(
        self,
        response_text: str,
    ) -> None:
        self.messages = FakeMessagesAPI(
            response_text=response_text,
        )


def verify_tools_are_disabled() -> None:
    """Finalization Round 不得向模型暴露工具。"""

    client = FakeClient(
        response_text=(
            "已完成代码修改和测试；"
            "Ruff 尚未执行。"
        )
    )
    registry = HookRegistry()
    stop_contexts: list[StopContext] = []

    def record_stop(
        context: StopContext,
    ) -> None:
        stop_contexts.append(context)

    registry.register(
        HookEvent.STOP,
        record_stop,
    )

    answer = generate_finalization_answer(
        client=client,
        system_prompt="test-system",
        model_id="fake-model",
        messages=[
            {
                "role": "user",
                "content": "修复示例问题",
            }
        ],
        hook_registry=registry,
    )

    assert (
        answer
        == "已完成代码修改和测试；"
        "Ruff 尚未执行。"
    )
    assert len(client.messages.calls) == 1

    request = client.messages.calls[0]

    assert request["system"] == "test-system"

    # 能力层没有提供 tools，而不是只靠 Prompt 禁止。
    assert "tools" not in request

    final_message = request[
        "messages"
    ][-1]

    assert (
        final_message["content"]
        == FINALIZATION_INSTRUCTION
    )

    assert len(stop_contexts) == 1
    assert stop_contexts[0].forced is True
    assert (
        stop_contexts[0].agent_round
        == MAX_TOOL_ENABLED_ROUNDS + 1
    )

    print("[PASS] Finalization Round 没有暴露工具")
    print("[PASS] 强制总结触发 forced Stop 事件")


def verify_blocked_stop_cannot_extend_budget() -> None:
    """硬预算耗尽后，Stop Hook 不能无限追加轮次。"""

    client = FakeClient(
        response_text="任务尚未完全完成。"
    )
    registry = HookRegistry()

    def reject_stop(
        _context: StopContext,
    ) -> HookResult:
        return HookResult(
            blocked=True,
            reason="仍有未完成计划",
        )

    registry.register(
        HookEvent.STOP,
        reject_stop,
    )

    answer = generate_finalization_answer(
        client=client,
        system_prompt="test-system",
        model_id="fake-model",
        messages=[],
        hook_registry=registry,
    )

    assert answer == "任务尚未完全完成。"
    assert len(client.messages.calls) == 1

    print(
        "[PASS] Stop Hook 拒绝不会突破硬轮次预算"
    )


def main() -> None:
    """离线验证强制总结轮。"""

    verify_tools_are_disabled()
    verify_blocked_stop_cannot_extend_budget()

    print("\nFinalization Round 离线验证通过")


if __name__ == "__main__":
    main()
