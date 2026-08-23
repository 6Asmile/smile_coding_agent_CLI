"""离线验证上下文指标统计。"""

from typing import Any

from coding_agent.context.metrics import (
    collect_context_stats,
    format_context_stats,
)


class FakeContentBlock:
    """模拟 Anthropic SDK 返回的 ContentBlock。"""

    def __init__(
        self,
        payload: dict[str, Any],
    ) -> None:
        self.type = payload["type"]
        self.payload = payload

    def model_dump(
        self,
        *,
        mode: str,
    ) -> dict[str, Any]:
        """模拟 Pydantic model_dump。"""

        assert mode == "python"
        return dict(self.payload)


def main() -> None:
    """验证 dict 和 SDK 风格 Block 都能被统计。"""

    tool_result_content = (
        "文件：hello.py\n"
        "1: def hello() -> str:\n"
        '2:     return "Hello"'
    )

    messages: list[dict[str, Any]] = [
        {
            "role": "user",
            "content": "请读取 hello.py。",
        },
        {
            "role": "assistant",
            "content": [
                FakeContentBlock(
                    {
                        "type": "text",
                        "text": "我来读取文件。",
                    }
                ),
                FakeContentBlock(
                    {
                        "type": "tool_use",
                        "id": "call_001",
                        "name": "read_file",
                        "input": {
                            "path": "hello.py"
                        },
                    }
                ),
            ],
        },
        {
            "role": "user",
            "content": [
                {
                    "type": "tool_result",
                    "tool_use_id": "call_001",
                    "content": tool_result_content,
                    "is_error": False,
                }
            ],
        },
    ]

    tools = [
        {
            "name": "read_file",
            "description": "读取工作区文件。",
            "input_schema": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string"
                    }
                },
                "required": ["path"],
            },
        }
    ]

    stats = collect_context_stats(
        messages=messages,
        system_prompt="你是一个测试 Agent。",
        tools=tools,
    )

    assert stats.message_count == 3
    assert stats.tool_use_count == 1
    assert stats.tool_result_count == 1

    assert (
        stats.tool_result_chars
        == len(tool_result_content)
    )

    assert stats.static_chars > 0
    assert stats.history_chars > 0

    assert (
        stats.total_chars
        == stats.static_chars
        + stats.history_chars
    )

    assert stats.estimated_tokens > 0

    print(
        format_context_stats(
            agent_name="test-agent",
            stats=stats,
        )
    )

    print("[PASS] 消息数量统计正确")
    print("[PASS] SDK 风格 ToolUseBlock 统计正确")
    print("[PASS] dict 风格 ToolResult 统计正确")
    print("[PASS] 工具结果字符数统计正确")
    print("[PASS] 静态内容和历史内容分别统计")
    print("[PASS] 上下文 Token 近似估算成功")
    print("[PASS] 上下文指标离线验证通过")


if __name__ == "__main__":
    main()
