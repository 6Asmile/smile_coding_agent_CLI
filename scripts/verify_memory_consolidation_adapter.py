"""离线验证 Memory Consolidation 模型适配器。"""

import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import httpx2
from anthropic import APIConnectionError

PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from coding_agent.memory.consolidation import (
    CONSOLIDATION_INPUT_CHAR_LIMIT,
    MemoryConsolidatorUnavailableError,
)
from coding_agent.memory.models import MemoryRecord
from coding_agent.model_client import (
    MEMORY_CONSOLIDATION_MAX_TOKENS,
    AnthropicMemoryConsolidator,
    build_memory_consolidation_input,
)


def check(condition: bool, message: str) -> None:
    """输出统一断言。"""

    if not condition:
        raise AssertionError(message)

    print(f"[PASS] {message}")


def record_with_body(body: str) -> MemoryRecord:
    """构造测试记录。"""

    return MemoryRecord(
        record_id="11111111-1111-4111-8111-111111111111",
        name="python-test-convention",
        description="项目测试约定",
        memory_type="project",
        body=body,
    )


class FakeMessages:
    """记录模型请求并返回指定文本。"""

    def __init__(
        self,
        *,
        response_text: str = "[]",
        error: Exception | None = None,
    ) -> None:
        self.response_text = response_text
        self.error = error
        self.calls: list[dict[str, Any]] = []

    def create(self, **kwargs: Any) -> SimpleNamespace:
        self.calls.append(kwargs)

        if self.error is not None:
            raise self.error

        content = (
            []
            if not self.response_text
            else [SimpleNamespace(type="text", text=self.response_text)]
        )

        return SimpleNamespace(content=content)


class FakeClient:
    """只暴露适配器需要的 messages 接口。"""

    def __init__(self, messages: FakeMessages) -> None:
        self.messages = messages


def main() -> None:
    """执行适配器全部离线验证。"""

    record = record_with_body("项目使用 pytest 运行测试。")
    model_input = build_memory_consolidation_input(records=(record,))
    encoded_payload = model_input.split(
        "<existing-memory-records>\n",
        maxsplit=1,
    )[1].split("\n</existing-memory-records>", maxsplit=1)[0]
    payload = json.loads(encoded_payload)

    check(
        payload[0]["record_id"] == record.record_id,
        "模型输入包含永久 record_id",
    )
    check(
        payload[0]["revision"] == record.revision,
        "模型输入包含 revision",
    )
    check(
        payload[0]["created_at"] == record.created_at.isoformat()
        and payload[0]["updated_at"] == record.updated_at.isoformat(),
        "模型输入包含创建与更新时间",
    )
    check(
        payload[0]["body"] == record.body,
        "模型输入保留完整正文",
    )

    oversized_record = record_with_body(
        "x" * (CONSOLIDATION_INPUT_CHAR_LIMIT + 1)
    )

    try:
        build_memory_consolidation_input(records=(oversized_record,))
    except MemoryConsolidatorUnavailableError:
        pass
    else:
        raise AssertionError("超预算输入必须降级拒绝")

    check(
        oversized_record.body.endswith("x"),
        "输入超预算时不会原地截断记录正文",
    )

    fake_messages = FakeMessages(response_text='[{"ok":true}]')
    fake_client = FakeClient(fake_messages)
    consolidator = AnthropicMemoryConsolidator(
        client=cast(Any, fake_client),
        model_id="test-model",
    )

    response_text = consolidator(records=(record,))
    check(
        response_text == '[{"ok":true}]',
        "适配器原样返回供应商文本供领域层解析",
    )
    check(
        len(fake_messages.calls) == 1,
        "Consolidator 只发起一次模型请求",
    )

    request = fake_messages.calls[0]
    check(
        request["max_tokens"] == MEMORY_CONSOLIDATION_MAX_TOKENS,
        "Consolidator 使用独立输出预算",
    )
    check(
        request["thinking"] == {"type": "disabled"},
        "Consolidator 默认关闭 Thinking",
    )
    check(
        "tools" not in request,
        "Consolidator 没有注册任何工具",
    )
    check(
        "Memory 整理器" in request["system"],
        "Consolidator 使用专用 System Prompt",
    )

    empty_adapter = AnthropicMemoryConsolidator(
        client=cast(Any, FakeClient(FakeMessages(response_text=""))),
        model_id="test-model",
    )
    try:
        empty_adapter(records=(record,))
    except MemoryConsolidatorUnavailableError:
        pass
    else:
        raise AssertionError("供应商空响应必须转换为领域异常")

    provider_error = APIConnectionError(
        request=httpx2.Request("POST", "https://example.invalid")
    )
    failing_adapter = AnthropicMemoryConsolidator(
        client=cast(
            Any,
            FakeClient(FakeMessages(error=provider_error)),
        ),
        model_id="test-model",
    )
    try:
        failing_adapter(records=(record,))
    except MemoryConsolidatorUnavailableError as error:
        check(
            isinstance(error.__cause__, APIConnectionError),
            "供应商 API 异常被翻译并保留原始 cause",
        )
    else:
        raise AssertionError("供应商 API 异常必须转换为领域异常")

    print("\nMemory Consolidation 模型适配器离线验证通过")
    print("本次验证使用假客户端，未调用真实 LLM")


if __name__ == "__main__":
    main()
