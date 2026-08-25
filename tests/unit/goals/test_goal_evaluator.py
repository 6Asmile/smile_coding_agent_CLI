"""Goal evaluator 严格协议与无工具调用测试。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pytest

from coding_agent.goals import (
    AnthropicGoalEvaluator,
    GoalEvaluationError,
    parse_goal_evaluation,
)


@pytest.mark.parametrize(
    "payload",
    [
        "{}",
        '{"ok":true,"reason":"完成"}',
        '{"ok":true,"reason":"完成","impossible":false,"extra":1}',
        '[true,"完成",false]',
        '{"ok":1,"reason":"完成","impossible":false}',
        '{"ok":false,"reason":"","impossible":false}',
        '{"ok":true,"reason":"完成","impossible":true}',
        '```json\n{"ok":true,"reason":"完成","impossible":false}\n```',
    ],
)
def test_goal_evaluation_rejects_non_strict_json(payload: str) -> None:
    with pytest.raises(GoalEvaluationError):
        parse_goal_evaluation(payload)


def test_goal_evaluation_accepts_exact_contract_and_trims_reason() -> None:
    result = parse_goal_evaluation('{"ok":false,"reason":"  还缺少测试证据  ","impossible":false}')

    assert result.ok is False
    assert result.reason == "还缺少测试证据"
    assert result.impossible is False


@dataclass
class TextBlock:
    type: str
    text: str


@dataclass
class Response:
    content: list[TextBlock]


class FakeMessagesAPI:
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def create(self, **kwargs: Any) -> Response:
        self.calls.append(kwargs)
        return Response(
            content=[
                TextBlock(
                    type="text",
                    text=('{"ok":true,"reason":"工具结果证明测试通过","impossible":false}'),
                )
            ]
        )


class FakeClient:
    def __init__(self) -> None:
        self.messages = FakeMessagesAPI()


@pytest.mark.asyncio
async def test_anthropic_evaluator_uses_bounded_read_only_context_without_tools() -> None:
    client = FakeClient()
    evaluator = AnthropicGoalEvaluator(
        client=client,
        model_id="test-model",
        transcript_max_characters=180,
    )
    messages = [
        {"role": "user", "content": "BEGIN-目标" + "x" * 300},
        {"role": "assistant", "content": "y" * 300 + "END-证据"},
    ]
    before = [dict(message) for message in messages]

    result = await evaluator.evaluate(condition="测试通过", messages=messages)

    assert result.ok is True
    assert messages == before
    call = client.messages.calls[0]
    assert "tools" not in call
    assert call["thinking"] == {"type": "disabled"}
    prompt = call["messages"][0]["content"]
    assert "BEGIN-目标" in prompt
    assert "END-证据" in prompt
    assert "中间内容已省略" in prompt
