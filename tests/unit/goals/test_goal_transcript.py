"""Goal evaluator 对话证据预算测试。"""

from __future__ import annotations

from copy import deepcopy

import pytest

from coding_agent.goals import (
    TRANSCRIPT_OMISSION_MARKER,
    GoalValidationError,
    render_goal_transcript,
)


def test_short_transcript_keeps_roles_text_and_tool_facts() -> None:
    messages = [
        {"role": "user", "content": "运行测试"},
        {
            "role": "assistant",
            "content": [
                {"type": "text", "text": "开始执行"},
                {
                    "type": "tool_use",
                    "name": "run_command",
                    "input": {"program": "pytest"},
                },
            ],
        },
        {
            "role": "user",
            "content": [
                {
                    "type": "tool_result",
                    "content": "12 passed",
                    "is_error": False,
                }
            ],
        },
    ]

    transcript = render_goal_transcript(messages)

    assert "USER:\n运行测试" in transcript
    assert "[工具调用 run_command" in transcript
    assert '"program": "pytest"' in transcript
    assert "[工具结果]\n12 passed" in transcript


def test_oversized_transcript_preserves_head_and_tail_with_explicit_marker() -> None:
    messages = [
        {"role": "user", "content": "HEAD-原始目标" + "a" * 240},
        {"role": "assistant", "content": "MIDDLE-过程" + "b" * 500},
        {"role": "user", "content": "c" * 240 + "TAIL-最终证据"},
    ]

    transcript = render_goal_transcript(messages, max_characters=220)

    assert len(transcript) == 220
    assert transcript.startswith("USER:\nHEAD-原始目标")
    assert transcript.endswith("TAIL-最终证据")
    assert TRANSCRIPT_OMISSION_MARKER in transcript
    assert "MIDDLE-过程" not in transcript


def test_rendering_does_not_mutate_original_messages() -> None:
    messages = [
        {
            "role": "assistant",
            "content": [
                {"type": "text", "text": "只读证据"},
                {"type": "tool_result", "content": "ok", "is_error": False},
            ],
        }
    ]
    before = deepcopy(messages)

    render_goal_transcript(messages, max_characters=200)

    assert messages == before


def test_transcript_rejects_invalid_budget_and_message_shape() -> None:
    with pytest.raises(GoalValidationError, match="过小"):
        render_goal_transcript([], max_characters=10)

    with pytest.raises(GoalValidationError, match="映射对象"):
        render_goal_transcript(["invalid"])  # type: ignore[list-item]
