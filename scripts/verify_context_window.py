"""离线验证确定性上下文滑动窗口。"""

from typing import Any

from coding_agent.context.protocol import (
    group_message_history,
)
from coding_agent.context.window import (
    select_message_window,
)


def build_tool_exchange(
    *,
    index: int,
    result_chars: int,
) -> list[dict[str, Any]]:
    """创建一组合法的工具调用和工具结果消息。"""

    tool_call_id = f"call_{index:03d}"

    assistant_message = {
        "role": "assistant",
        "content": [
            {
                "type": "text",
                "text": (
                    f"准备执行第 {index} 次读取。"
                ),
            },
            {
                "type": "tool_use",
                "id": tool_call_id,
                "name": "read_file",
                "input": {
                    "path": (
                        f"file_{index}.py"
                    )
                },
            },
        ],
    }

    user_result_message = {
        "role": "user",
        "content": [
            {
                "type": "tool_result",
                "tool_use_id": tool_call_id,
                "content": (
                    str(index) * result_chars
                ),
                "is_error": False,
            }
        ],
    }

    return [
        assistant_message,
        user_result_message,
    ]


def main() -> None:
    """验证窗口只按完整原子组进行裁剪。"""

    initial_message = {
        "role": "user",
        "content": "请依次调查四个文件。",
    }

    messages: list[dict[str, Any]] = [
        initial_message,
    ]

    for index in range(1, 5):
        messages.extend(
            build_tool_exchange(
                index=index,
                result_chars=100,
            )
        )

    original_groups = (
        group_message_history(
            messages
        )
    )

    assert len(original_groups) == 5

    # 预算恰好容纳：
    # 初始任务 + 最近两个工具交互。
    target_budget = (
        original_groups[0].char_count
        + original_groups[3].char_count
        + original_groups[4].char_count
    )

    window = select_message_window(
        messages=messages,
        max_history_chars=target_budget,
        min_recent_groups=2,
    )

    assert window.original_group_count == 5
    assert window.kept_group_count == 3
    assert window.dropped_group_count == 2
    assert window.compacted is True
    assert window.over_budget is False

    # 初始任务必须保留。
    assert (
        window.messages[0]
        == initial_message
    )

    # 最近两个工具交互一共包含四条消息。
    assert (
        window.messages[1:]
        == messages[-4:]
    )

    # 裁剪后的历史仍然能通过工具协议分组。
    selected_groups = (
        group_message_history(
            window.messages
        )
    )

    assert len(selected_groups) == 3
    assert (
        selected_groups[1].kind
        == "tool_exchange"
    )
    assert (
        selected_groups[2].kind
        == "tool_exchange"
    )

    print("[PASS] 初始用户任务始终保留")
    print("[PASS] 最近两个原子组始终保留")
    print("[PASS] 较旧原子组按整体删除")
    print("[PASS] 裁剪后工具协议仍然完整")

    # 极小预算仍然不能删除初始任务和最近组。
    tiny_window = select_message_window(
        messages=messages,
        max_history_chars=1,
        min_recent_groups=1,
    )

    assert tiny_window.kept_group_count == 2
    assert tiny_window.dropped_group_count == 3
    assert tiny_window.over_budget is True

    assert (
        tiny_window.messages[0]
        == initial_message
    )
    assert (
        tiny_window.messages[-2:]
        == messages[-2:]
    )

    print("[PASS] 极小预算不会删除初始任务")
    print("[PASS] 必须保留内容超限时标记 over_budget")

    # 选择函数不能修改原始消息列表。
    assert len(messages) == 9
    assert len(original_groups) == 5

    print("[PASS] 窗口选择不会修改原始历史")

    try:
        select_message_window(
            messages=messages,
            max_history_chars=0,
        )
    except ValueError as error:
        assert "必须大于等于 1" in str(error)
    else:
        raise AssertionError(
            "非法字符预算应该被拒绝"
        )

    print("[PASS] 非法字符预算被拒绝")

    try:
        select_message_window(
            messages=messages,
            max_history_chars=1000,
            min_recent_groups=-1,
        )
    except ValueError as error:
        assert "不能小于 0" in str(error)
    else:
        raise AssertionError(
            "非法近期组数量应该被拒绝"
        )

    print("[PASS] 非法近期组数量被拒绝")
    print("[PASS] 确定性上下文窗口离线验证通过")


if __name__ == "__main__":
    main()
