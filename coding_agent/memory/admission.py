"""控制 MemoryCandidate 是否可以转换并持久化为 MemoryRecord。"""

import re
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Literal

from coding_agent.memory.extraction import MemoryCandidate
from coding_agent.memory.file_store import FileMemoryStore
from coding_agent.memory.models import MemoryRecord

# 这些措辞通常说明信息只适用于当前任务或当前会话。
#
# 即使模型错误地把 scope 标成 persistent，
# 确定性准入层仍然必须拒绝。
TEMPORARY_MEMORY_MARKERS: tuple[str, ...] = (
    # 英文临时措辞。
    "this session",
    "current session",
    "this turn",
    "current turn",
    "this task",
    "current task",
    "for now",
    "just this time",
    "today only",
    # 中文临时措辞。
    "本次会话",
    "当前会话",
    "这一轮",
    "当前轮次",
    "本次任务",
    "当前任务",
    "这次任务",
    "仅本次",
    "只在本次",
    "暂时",
    "今天有效",
)


# 敏感值检测不是完整的 DLP 系统，
# 但可以阻止最常见的凭证被写入明文 Memory。
#
# 注意：
# 单独出现“API Key”几个字不一定是秘密；
# 这里主要检测“字段名 + 实际值”等形式。
SENSITIVE_MEMORY_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"(?i)\b"
        r"(?:api[_\s-]?key"
        r"|access[_\s-]?token"
        r"|refresh[_\s-]?token"
        r"|password"
        r"|client[_\s-]?secret"
        r"|secret)"
        r"\b\s*[:=]\s*"
        r"[\"']?[^\s\"']{4,}"
    ),
    re.compile(r"(?i)\bsk-[a-z0-9_-]{10,}\b"),
    re.compile(r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----"),
    re.compile(
        (
            r"(?:密码|口令|访问令牌|刷新令牌|密钥)"
            r"\s*[:：=]\s*\S{4,}"
        ),
        re.IGNORECASE,
    ),
)


MemoryAdmissionReason = Literal[
    "accepted",
    "current_task",
    "temporary_marker",
    "sensitive_content",
    "duplicate",
]


@dataclass(
    frozen=True,
    slots=True,
)
class MemoryAdmissionDecision:
    """一条候选 Memory 的准入判断结果。"""

    candidate: MemoryCandidate
    accepted: bool
    reason: MemoryAdmissionReason


@dataclass(
    frozen=True,
    slots=True,
)
class MemoryPersistenceResult:
    """一批 Memory 候选的持久化结果。"""

    decisions: tuple[MemoryAdmissionDecision, ...]

    # 真正写入 FileMemoryStore 的记录。
    stored_records: tuple[MemoryRecord, ...]

    # 本次是否因为产生新记录而重建过 Index。
    index_rebuilt: bool


def normalize_memory_comparison_text(
    value: str,
) -> str:
    """
    规范化用于比较的 Memory 文本。

    使用 casefold 而不是 lower，
    使大小写比较对更多 Unicode 字符更稳定。
    """

    if not isinstance(value, str):
        raise TypeError("Memory 比较文本必须是字符串")

    return " ".join(value.casefold().split())


def candidate_searchable_text(
    candidate: MemoryCandidate,
) -> str:
    """合并候选的可检查字段。"""

    if not isinstance(candidate, MemoryCandidate):
        raise TypeError("candidate 必须是 MemoryCandidate")

    return normalize_memory_comparison_text(
        f"{candidate.name}\n"
        f"{candidate.description}\n"
        f"{candidate.body}"
    )


def contains_temporary_marker(
    candidate: MemoryCandidate,
) -> bool:
    """判断候选是否包含明显的临时任务措辞。"""

    searchable_text = candidate_searchable_text(candidate)

    return any(marker.casefold() in searchable_text for marker in TEMPORARY_MEMORY_MARKERS)


def contains_sensitive_content(
    candidate: MemoryCandidate,
) -> bool:
    """判断候选是否可能包含明文凭证。"""

    searchable_text = (
        f"{candidate.name}\n"
        f"{candidate.description}\n"
        f"{candidate.body}"
    )

    return any(pattern.search(searchable_text) is not None for pattern in SENSITIVE_MEMORY_PATTERNS)


def is_duplicate_candidate(
    candidate: MemoryCandidate,
    existing_records: Iterable[MemoryRecord],
) -> bool:
    """
    判断候选是否与现有 Memory 重复。

    当前使用确定性精确去重：
    1. 正文规范化后完全相同；或者
    2. 类型、名称、描述同时相同。

    不在这里使用模糊相似度，
    避免把语义接近但实际不同的信息错误删除。
    """

    if not isinstance(candidate, MemoryCandidate):
        raise TypeError("candidate 必须是 MemoryCandidate")

    normalized_candidate_name = normalize_memory_comparison_text(candidate.name)

    normalized_candidate_description = normalize_memory_comparison_text(candidate.description)

    normalized_candidate_body = normalize_memory_comparison_text(candidate.body)

    for record in existing_records:
        if not isinstance(record, MemoryRecord):
            raise TypeError("existing_records 中的元素必须是 MemoryRecord")

        normalized_record_body = normalize_memory_comparison_text(record.body)

        if normalized_candidate_body == normalized_record_body:
            return True

        same_identity = (
            candidate.memory_type == record.memory_type
            and normalized_candidate_name == normalize_memory_comparison_text(record.name)
            and normalized_candidate_description
            == normalize_memory_comparison_text(record.description)
        )

        if same_identity:
            return True

    return False


def evaluate_memory_candidate(
    candidate: MemoryCandidate,
    *,
    existing_records: Iterable[MemoryRecord],
) -> MemoryAdmissionDecision:
    """
    对一条候选执行确定性的持久化准入检查。

    检查顺序有明确含义：
    1. scope；
    2. 临时措辞；
    3. 敏感信息；
    4. 重复内容。
    """

    if not isinstance(candidate, MemoryCandidate):
        raise TypeError("candidate 必须是 MemoryCandidate")

    normalized_existing_records = tuple(existing_records)

    if candidate.scope != "persistent":
        return MemoryAdmissionDecision(
            candidate=candidate,
            accepted=False,
            reason="current_task",
        )

    if contains_temporary_marker(candidate):
        return MemoryAdmissionDecision(
            candidate=candidate,
            accepted=False,
            reason="temporary_marker",
        )

    if contains_sensitive_content(candidate):
        return MemoryAdmissionDecision(
            candidate=candidate,
            accepted=False,
            reason="sensitive_content",
        )

    if is_duplicate_candidate(
        candidate,
        normalized_existing_records,
    ):
        return MemoryAdmissionDecision(
            candidate=candidate,
            accepted=False,
            reason="duplicate",
        )

    return MemoryAdmissionDecision(
        candidate=candidate,
        accepted=True,
        reason="accepted",
    )


def candidate_to_record(
    candidate: MemoryCandidate,
) -> MemoryRecord:
    """
    把已经通过准入检查的候选转换为持久化记录。

    record_id、revision、created_at、updated_at
    全部由 MemoryRecord/Harness 生成，
    不接受模型提供这些系统字段。
    """

    if not isinstance(candidate, MemoryCandidate):
        raise TypeError("candidate 必须是 MemoryCandidate")

    if candidate.scope != "persistent":
        raise ValueError("只有 persistent 候选可以转换为 MemoryRecord")

    return MemoryRecord(
        name=candidate.name,
        description=candidate.description,
        memory_type=candidate.memory_type,
        body=candidate.body,
    )


def persist_memory_candidates(
    store: FileMemoryStore,
    candidates: Iterable[MemoryCandidate],
) -> MemoryPersistenceResult:
    """
    执行一批候选的准入、落盘和 Index 重建。

    同一批候选中先被接受的记录会立即加入
    existing_records，因此本批后续重复候选也会被拒绝。
    """

    if not isinstance(store, FileMemoryStore):
        raise TypeError("store 必须是 FileMemoryStore")

    normalized_candidates = tuple(candidates)

    for candidate in normalized_candidates:
        if not isinstance(candidate, MemoryCandidate):
            raise TypeError("candidates 中的元素必须是 MemoryCandidate")

    existing_records = list(store.list_records())

    decisions: list[MemoryAdmissionDecision] = []
    stored_records: list[MemoryRecord] = []

    try:
        for candidate in normalized_candidates:
            decision = evaluate_memory_candidate(
                candidate,
                existing_records=existing_records,
            )

            decisions.append(decision)

            if not decision.accepted:
                continue

            record = candidate_to_record(candidate)

            store.create(record)

            # 必须在成功写入之后再更新内存中的现有记录集合。
            existing_records.append(record)
            stored_records.append(record)

    finally:
        # 如果批处理中途失败，但前面已经成功写入部分记录，
        # 仍然重建 Index，使派生数据与正文主数据保持一致。
        if stored_records:
            store.rebuild_index()

    return MemoryPersistenceResult(
        decisions=tuple(decisions),
        stored_records=tuple(stored_records),
        index_rebuilt=bool(stored_records),
    )
