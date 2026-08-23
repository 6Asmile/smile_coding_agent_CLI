"""离线验证上下文原子消息组。"""

from typing import Any

from coding_agent.context.protocol import (
    flatten_message_groups,
    group_message_history,
)
from coding_agent.errors import (
    ContextProtocolError,
)


class FakeToolUseBlock:
    """模拟 Anthropic SDK 的 ToolUseBlock。"""

    type = "tool_use"

    def __init__(
        self,
        *,
        tool_call_id: str,
        name: str,
        tool_input: dict[str, Any],
    ) -> None:
        self.id = tool_call_id
        self.name = name
        self.input = tool_input


def expect_protocol_error(
    *,
    messages: list[dict[str, Any]],
    expected_text: str,
) -> None:
    """断言给定消息历史会触发协议错误。"""

    try:
        group_message_history(messages)
    except ContextProtocolError as error:
        assert expected_text in str(error)
    else:
        raise AssertionError(
            "消息历史应该触发协议错误"
        )


def main() -> None:
    """验证合法分组和常见非法消息历史。"""

    initial_user_message = {
        "role": "user",
        "content": "请读取两个文件。",
    }

    assistant_tool_message = {
        "role": "assistant",
        "content": [
            FakeToolUseBlock(
                tool_call_id="call_001",
                name="read_file",
                tool_input={
                    "path": "hello.py"
                },
            ),
            FakeToolUseBlock(
                tool_call_id="call_002",
                name="read_file",
                tool_input={
                    "path": "summary.md"
                },
            ),
        ],
    }

    user_tool_result_message = {
        "role": "user",
        "content": [
            {
                "type": "tool_result",
                "tool_use_id": "call_001",
                "content": "hello.py 内容",
                "is_error": False,
            },
            {
                "type": "tool_result",
                "tool_use_id": "call_002",
                "content": "summary.md 内容",
                "is_error": False,
            },
        ],
    }

    valid_messages = [
        initial_user_message,
        assistant_tool_message,
        user_tool_result_message,
    ]

    groups = group_message_history(
        valid_messages
    )

    assert len(groups) == 2

    assert groups[0].kind == "single"
    assert groups[0].message_count == 1

    assert groups[1].kind == "tool_exchange"
    assert groups[1].message_count == 2

    assert (
        flatten_message_groups(groups)
        == valid_messages
    )

    print("[PASS] 普通用户消息形成单消息组")
    print("[PASS] 多工具调用与结果形成原子组")
    print("[PASS] 原子组可以无损恢复原消息历史")

    orphan_result_messages = [
        initial_user_message,
        user_tool_result_message,
    ]

    expect_protocol_error(
        messages=orphan_result_messages,
        expected_text="孤立的 tool_result",
    )

    print("[PASS] 孤立 tool_result 被拒绝")

    missing_result_messages = [
        initial_user_message,
        assistant_tool_message,
    ]

    expect_protocol_error(
        messages=missing_result_messages,
        expected_text="缺少 user tool_result",
    )

    print("[PASS] 缺少工具结果被拒绝")

    mismatched_result_message = {
        "role": "user",
        "content": [
            {
                "type": "tool_result",
                "tool_use_id": "call_999",
                "content": "错误结果",
                "is_error": False,
            }
        ],
    }

    expect_protocol_error(
        messages=[
            initial_user_message,
            assistant_tool_message,
            mismatched_result_message,
        ],
        expected_text="调用 ID 不匹配",
    )

    print("[PASS] 调用 ID 不匹配被拒绝")

    duplicate_tool_use_message = {
        "role": "assistant",
        "content": [
            FakeToolUseBlock(
                tool_call_id="call_001",
                name="read_file",
                tool_input={
                    "path": "hello.py"
                },
            ),
            FakeToolUseBlock(
                tool_call_id="call_001",
                name="read_file",
                tool_input={
                    "path": "summary.md"
                },
            ),
        ],
    }

    expect_protocol_error(
        messages=[
            initial_user_message,
            duplicate_tool_use_message,
            user_tool_result_message,
        ],
        expected_text="重复调用 ID",
    )

    print("[PASS] 重复 tool_use ID 被拒绝")
    print("[PASS] 原子消息组离线验证通过")


if __name__ == "__main__":
    main()
