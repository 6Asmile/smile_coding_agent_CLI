"""离线验证 Memory Consolidation 的纯计算阶段。"""

import sys
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from coding_agent.memory.consolidation import (
    ConsolidatedMemoryDraft,
    build_consolidated_records,
    select_consolidation_survivor,
)
from coding_agent.memory.extraction import MemoryCandidate
from coding_agent.memory.models import MemoryRecord


def check(condition: bool, message: str) -> None:
    """输出统一断言。"""

    if not condition:
        raise AssertionError(message)

    print(f"[PASS] {message}")


def expect_error(
    action: Callable[[], Any],
    expected_error: type[BaseException],
    message: str,
) -> None:
    """验证操作抛出预期异常。"""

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
    description: str,
    body: str,
    revision: int,
    created_at: datetime,
    updated_at: datetime,
) -> MemoryRecord:
    """构造具有明确版本和时间的 Memory。"""

    return MemoryRecord(
        record_id=record_id,
        name=name,
        description=description,
        memory_type="project",
        body=body,
        revision=revision,
        created_at=created_at,
        updated_at=updated_at,
    )


def build_draft(
    *,
    source_record_ids: tuple[str, ...],
    name: str,
    description: str,
    body: str,
) -> ConsolidatedMemoryDraft:
    """构造合法的 Consolidation 草稿。"""

    return ConsolidatedMemoryDraft(
        source_record_ids=source_record_ids,
        candidate=MemoryCandidate(
            name=name,
            description=description,
            memory_type="project",
            body=body,
            scope="persistent",
        ),
    )


def main() -> None:
    """执行纯计算阶段的全部验证。"""

    first_created_at = datetime(2026, 8, 1, tzinfo=UTC)
    first_updated_at = datetime(2026, 8, 2, tzinfo=UTC)
    second_created_at = datetime(2026, 8, 3, tzinfo=UTC)
    second_updated_at = datetime(2026, 8, 4, tzinfo=UTC)

    older_record = build_record(
        record_id="11111111-1111-4111-8111-111111111111",
        name="pytest-command",
        description="项目测试命令",
        body="项目使用 pytest。",
        revision=2,
        created_at=first_created_at,
        updated_at=first_updated_at,
    )
    newer_record = build_record(
        record_id="22222222-2222-4222-8222-222222222222",
        name="pytest-convention",
        description="项目测试约定",
        body="修改 Python 代码后运行目标 pytest。",
        revision=4,
        created_at=second_created_at,
        updated_at=second_updated_at,
    )

    survivor = select_consolidation_survivor(
        (
            older_record,
            newer_record,
        )
    )
    check(
        survivor is newer_record,
        "最近更新的记录被确定为 survivor",
    )

    merged_draft = build_draft(
        source_record_ids=(
            older_record.record_id,
            newer_record.record_id,
        ),
        name="pytest-convention",
        description="项目使用 pytest 的测试约定",
        body="项目使用 pytest；修改 Python 代码后先运行目标测试。",
    )

    original_records = (
        older_record,
        newer_record,
    )
    original_snapshot = tuple(original_records)

    merged_records = build_consolidated_records(
        (merged_draft,),
        original_records,
    )

    check(
        len(merged_records) == 1,
        "两条来源记录被合并为一条最终记录",
    )

    merged_record = merged_records[0]

    check(
        merged_record.record_id == newer_record.record_id,
        "合并结果保留 survivor 的永久 UUID",
    )
    check(
        merged_record.created_at == newer_record.created_at,
        "合并结果保留 survivor 的 created_at",
    )
    check(
        merged_record.revision == newer_record.revision + 1,
        "合并操作使 survivor revision 增加一次",
    )
    check(
        merged_record.updated_at > newer_record.updated_at,
        "合并结果 updated_at 严格晚于 survivor",
    )
    check(
        older_record.record_id
        not in {record.record_id for record in merged_records},
        "非 survivor 的来源 ID 不再出现在最终集合",
    )
    check(
        original_records == original_snapshot,
        "纯计算阶段没有修改输入记录集合",
    )

    unchanged_record = build_record(
        record_id="33333333-3333-4333-8333-333333333333",
        name="comment-language",
        description="项目注释语言约定",
        body="教学注释优先使用中文。",
        revision=3,
        created_at=first_created_at,
        updated_at=second_updated_at,
    )
    unchanged_draft = build_draft(
        source_record_ids=(unchanged_record.record_id,),
        name=unchanged_record.name,
        description=unchanged_record.description,
        body=unchanged_record.body,
    )
    unchanged_result = build_consolidated_records(
        (unchanged_draft,),
        (unchanged_record,),
    )
    check(
        unchanged_result[0] is unchanged_record,
        "单条来源且内容未变化时复用原记录",
    )
    check(
        unchanged_result[0].revision == unchanged_record.revision,
        "无变化整理不会产生无意义 revision",
    )

    changed_draft = build_draft(
        source_record_ids=(unchanged_record.record_id,),
        name=unchanged_record.name,
        description="项目中文教学注释约定",
        body="教学代码中的关键注释优先使用中文。",
    )
    changed_result = build_consolidated_records(
        (changed_draft,),
        (unchanged_record,),
    )
    check(
        changed_result[0].record_id == unchanged_record.record_id,
        "单条内容修订保留原 record_id",
    )
    check(
        changed_result[0].revision == unchanged_record.revision + 1,
        "单条内容变化使 revision 增加一次",
    )

    temporary_draft = build_draft(
        source_record_ids=(unchanged_record.record_id,),
        name="temporary-rule",
        description="本次任务的临时要求",
        body="只在本次任务中禁止创建文件。",
    )
    expect_error(
        lambda: build_consolidated_records(
            (temporary_draft,),
            (unchanged_record,),
        ),
        ValueError,
        "Consolidation 产生临时任务信息时被拒绝",
    )

    sensitive_draft = build_draft(
        source_record_ids=(unchanged_record.record_id,),
        name="service-credential",
        description="服务凭证",
        body="api_key=sk-this-must-not-be-stored",
    )
    expect_error(
        lambda: build_consolidated_records(
            (sensitive_draft,),
            (unchanged_record,),
        ),
        ValueError,
        "Consolidation 产生疑似敏感内容时被拒绝",
    )

    first_duplicate_draft = build_draft(
        source_record_ids=(older_record.record_id,),
        name="duplicate-a",
        description="重复结果 A",
        body="这是完全相同的最终正文。",
    )
    second_duplicate_draft = build_draft(
        source_record_ids=(newer_record.record_id,),
        name="duplicate-b",
        description="重复结果 B",
        body="这是完全相同的最终正文。",
    )
    expect_error(
        lambda: build_consolidated_records(
            (
                first_duplicate_draft,
                second_duplicate_draft,
            ),
            (
                older_record,
                newer_record,
            ),
        ),
        ValueError,
        "模型输出仍含重复记忆时被拒绝",
    )

    print("\nMemory Consolidation 纯计算阶段离线验证通过")
    print("本次验证未调用 LLM，也未读写真实 .memory 目录")


if __name__ == "__main__":
    main()
