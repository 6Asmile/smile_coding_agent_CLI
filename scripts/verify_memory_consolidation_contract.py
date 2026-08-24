"""离线验证 Memory Consolidation 的结构契约与覆盖约束。"""

import json
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

# 允许脚本既从 PyCharm 运行，也可以直接由 Python 执行。
PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from coding_agent.memory.consolidation import (
    ConsolidatedMemoryDraft,
    parse_consolidation_drafts,
    validate_consolidation_coverage,
)
from coding_agent.memory.models import MemoryRecord


def check(condition: bool, message: str) -> None:
    """输出统一的断言结果。"""

    if not condition:
        raise AssertionError(message)

    print(f"[PASS] {message}")


def expect_error(
    action: Callable[[], Any],
    expected_error: type[BaseException],
    message: str,
) -> None:
    """验证指定操作会抛出预期异常。"""

    try:
        action()
    except expected_error:
        print(f"[PASS] {message}")
        return

    raise AssertionError(message)


def build_record(
    *,
    record_id: str,
    name: str,
    body: str,
) -> MemoryRecord:
    """构造确定性的测试 Memory。"""

    return MemoryRecord(
        record_id=record_id,
        name=name,
        description=f"{name} 的说明",
        memory_type="project",
        body=body,
    )


def build_draft_payload(
    *,
    source_record_ids: list[str],
    name: str,
    body: str,
) -> dict[str, object]:
    """构造一条合法的模型 JSON 对象。"""

    return {
        "source_record_ids": source_record_ids,
        "name": name,
        "description": f"{name} 的说明",
        "type": "project",
        "body": body,
    }


def main() -> None:
    """执行全部离线验证。"""

    first_record = build_record(
        record_id="11111111-1111-4111-8111-111111111111",
        name="python-test-convention",
        body="项目使用 pytest 运行 Python 测试。",
    )
    second_record = build_record(
        record_id="22222222-2222-4222-8222-222222222222",
        name="python-test-command",
        body="修改代码后先运行目标 pytest。",
    )
    third_record = build_record(
        record_id="33333333-3333-4333-8333-333333333333",
        name="comment-language",
        body="项目中的教学注释优先使用中文。",
    )

    existing_records = (
        first_record,
        second_record,
        third_record,
    )

    valid_payload = [
        build_draft_payload(
            source_record_ids=[
                first_record.record_id,
                second_record.record_id,
            ],
            name="python-test-convention",
            body="项目使用 pytest；修改代码后先运行目标测试。",
        ),
        build_draft_payload(
            source_record_ids=[third_record.record_id],
            name="comment-language",
            body=third_record.body,
        ),
    ]

    drafts = parse_consolidation_drafts(
        json.dumps(
            valid_payload,
            ensure_ascii=False,
        )
    )

    check(
        len(drafts) == 2,
        "合法 Consolidation JSON 可以解析",
    )
    check(
        isinstance(drafts[0], ConsolidatedMemoryDraft),
        "解析结果为 ConsolidatedMemoryDraft",
    )
    check(
        drafts[0].source_record_ids
        == (
            first_record.record_id,
            second_record.record_id,
        ),
        "来源 UUID 被规范化并保留顺序",
    )
    check(
        drafts[0].candidate.scope == "persistent",
        "Consolidation 结果被强制标记为 persistent",
    )

    validate_consolidation_coverage(
        drafts,
        existing_records,
    )
    print("[PASS] 合并计划完整覆盖全部现有记录")

    expect_error(
        lambda: parse_consolidation_drafts(
            "```json\n[]\n```"
        ),
        ValueError,
        "Markdown 代码块不会被当作合法 JSON",
    )

    payload_with_extra_field = [
        {
            **valid_payload[0],
            "confidence": 0.99,
        }
    ]
    expect_error(
        lambda: parse_consolidation_drafts(
            json.dumps(payload_with_extra_field)
        ),
        ValueError,
        "模型额外发明字段会被拒绝",
    )

    payload_without_sources = [
        build_draft_payload(
            source_record_ids=[],
            name="invented-memory",
            body="模型不能凭空创造长期记忆。",
        )
    ]
    expect_error(
        lambda: parse_consolidation_drafts(
            json.dumps(payload_without_sources)
        ),
        ValueError,
        "没有来源记录的草稿会被拒绝",
    )

    payload_with_invalid_uuid = [
        build_draft_payload(
            source_record_ids=["not-a-uuid"],
            name="invalid-source",
            body="无效来源。",
        )
    ]
    expect_error(
        lambda: parse_consolidation_drafts(
            json.dumps(payload_with_invalid_uuid)
        ),
        ValueError,
        "非法来源 UUID 会被拒绝",
    )

    missing_record_payload = [
        build_draft_payload(
            source_record_ids=[first_record.record_id],
            name="first-only",
            body=first_record.body,
        ),
        build_draft_payload(
            source_record_ids=[second_record.record_id],
            name="second-only",
            body=second_record.body,
        ),
    ]
    missing_record_drafts = parse_consolidation_drafts(
        json.dumps(missing_record_payload)
    )
    expect_error(
        lambda: validate_consolidation_coverage(
            missing_record_drafts,
            existing_records,
        ),
        ValueError,
        "遗漏任意现有记录的计划会被拒绝",
    )

    duplicate_source_payload = [
        build_draft_payload(
            source_record_ids=[first_record.record_id],
            name="first-copy-a",
            body=first_record.body,
        ),
        build_draft_payload(
            source_record_ids=[first_record.record_id],
            name="first-copy-b",
            body=first_record.body,
        ),
        build_draft_payload(
            source_record_ids=[
                second_record.record_id,
                third_record.record_id,
            ],
            name="remaining-records",
            body="剩余记录。",
        ),
    ]
    duplicate_source_drafts = parse_consolidation_drafts(
        json.dumps(duplicate_source_payload)
    )
    expect_error(
        lambda: validate_consolidation_coverage(
            duplicate_source_drafts,
            existing_records,
        ),
        ValueError,
        "跨草稿重复引用同一记录会被拒绝",
    )

    unknown_source_payload = [
        build_draft_payload(
            source_record_ids=[
                first_record.record_id,
                second_record.record_id,
                third_record.record_id,
                "44444444-4444-4444-8444-444444444444",
            ],
            name="unknown-source",
            body="包含不存在的来源记录。",
        )
    ]
    unknown_source_drafts = parse_consolidation_drafts(
        json.dumps(unknown_source_payload)
    )
    expect_error(
        lambda: validate_consolidation_coverage(
            unknown_source_drafts,
            existing_records,
        ),
        ValueError,
        "引用不存在的记录会被拒绝",
    )

    expect_error(
        lambda: validate_consolidation_coverage(
            (),
            existing_records,
        ),
        ValueError,
        "有现有记录时空计划会被拒绝",
    )

    validate_consolidation_coverage(
        (),
        (),
    )
    print("[PASS] 空存储对应空计划是合法状态")

    expect_error(
        lambda: validate_consolidation_coverage(
            drafts,
            (),
        ),
        ValueError,
        "空存储不能产生 Consolidation 结果",
    )

    print("\nMemory Consolidation 契约离线验证通过")
    print("本次验证未调用 LLM，也未修改真实 .memory 目录")


if __name__ == "__main__":
    main()
