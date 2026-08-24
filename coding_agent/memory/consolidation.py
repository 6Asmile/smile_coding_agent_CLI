"""定义长期 Memory Consolidation 的计划结构和严格校验规则。"""

import json
from dataclasses import dataclass, replace
from typing import Protocol, cast
from uuid import UUID

from coding_agent.memory.admission import (
    contains_sensitive_content,
    contains_temporary_marker,
    is_duplicate_candidate,
)
from coding_agent.memory.extraction import MemoryCandidate
from coding_agent.memory.file_store import next_updated_at
from coding_agent.memory.models import MemoryRecord, MemoryType

# 达到这个数量后，才考虑执行长期记忆整理。
#
# 记录很少时频繁调用模型做 Consolidation：
# 1. 没有明显收益；
# 2. 增加模型调用成本；
# 3. 提高模型误改长期记忆的风险。
CONSOLIDATION_THRESHOLD = 10


# 发送给 Consolidation 模型的最大字符数。
#
# 该限制只作用于模型输入，不代表 Memory Store 最多只能保存这些内容。
CONSOLIDATION_INPUT_CHAR_LIMIT = 20_000


# 一次 Consolidation 最多允许返回多少条规范化记录。
#
# 当前限制与输入记录上限保持一致，防止一次整理反而让记录数量膨胀。
MAX_CONSOLIDATED_MEMORY_RECORDS = 30


# 一条整理结果最多允许合并多少条来源记录。
MAX_CONSOLIDATION_SOURCE_RECORDS = 30


# 模型输出中的每个对象只能包含这些字段。
#
# source_record_ids 表示这条整理结果依据了哪些旧记录。
# 其余字段表示整理后的规范化内容。
CONSOLIDATED_MEMORY_JSON_FIELDS: frozenset[str] = frozenset(
    {
        "source_record_ids",
        "name",
        "description",
        "type",
        "body",
    }
)


class MemoryConsolidatorUnavailableError(RuntimeError):
    """
    Consolidation 模型暂时不可用。

    这是可降级的外部依赖错误：
    原有 Memory 仍然保持不变，只是本次不执行整理。
    """


class MemoryConsolidator(Protocol):
    """定义 Consolidation 模型适配器的最小协议。"""

    def __call__(
        self,
        *,
        records: tuple[MemoryRecord, ...],
    ) -> str:
        """
        根据现有记录返回原始 JSON 整理计划。

        模型适配器只负责调用模型并提取文本；
        JSON 结构与覆盖关系由领域层负责检查。
        """

        ...


@dataclass(
    frozen=True,
    slots=True,
)
class ConsolidatedMemoryDraft:
    """
    Consolidation 模型产生的一条规范化记忆草稿。

    source_record_ids：

    - 只有一个 ID：表示保留或规范化一条旧记录；
    - 有多个 ID：表示将多条重复或冲突记录合并为一条；
    - 不允许为空：Consolidation 不能凭空创造长期记忆。

    candidate：

    - 保存整理后的名称、描述、类型和正文；
    - scope 被强制设置为 persistent；
    - 仍然只是草稿，不允许自行写入文件。
    """

    source_record_ids: tuple[str, ...]
    candidate: MemoryCandidate

    def __post_init__(self) -> None:
        """校验草稿本身的基本不变量。"""

        if not isinstance(self.source_record_ids, tuple):
            raise TypeError("source_record_ids 必须是 tuple")

        if not self.source_record_ids:
            raise ValueError("source_record_ids 不能为空")

        if len(self.source_record_ids) > MAX_CONSOLIDATION_SOURCE_RECORDS:
            raise ValueError(
                "Consolidation 来源记录数量超过上限："
                f"{len(self.source_record_ids)} > "
                f"{MAX_CONSOLIDATION_SOURCE_RECORDS}"
            )

        if len(set(self.source_record_ids)) != len(self.source_record_ids):
            raise ValueError("同一条 Consolidation 草稿中存在重复 source_record_id")

        if not isinstance(self.candidate, MemoryCandidate):
            raise TypeError("candidate 必须是 MemoryCandidate")

        if self.candidate.scope != "persistent":
            raise ValueError("Consolidation 结果必须是 persistent Memory")


def normalize_source_record_id(
    value: object,
    *,
    draft_index: int,
    source_index: int,
) -> str:
    """校验并规范化模型返回的来源记录 UUID。"""

    if not isinstance(value, str):
        raise TypeError(
            "Consolidation source_record_id 必须是字符串："
            f"draft_index={draft_index}, "
            f"source_index={source_index}"
        )

    normalized_value = value.strip()

    if not normalized_value:
        raise ValueError(
            "Consolidation source_record_id 不能为空："
            f"draft_index={draft_index}, "
            f"source_index={source_index}"
        )

    try:
        return str(UUID(normalized_value))
    except ValueError as error:
        raise ValueError(
            "Consolidation source_record_id 必须是合法 UUID："
            f"draft_index={draft_index}, "
            f"source_index={source_index}"
        ) from error


def parse_consolidation_drafts(
    response_text: str,
) -> tuple[ConsolidatedMemoryDraft, ...]:
    """
    严格解析模型返回的 Consolidation JSON 数组。

    合法示例：

        [
            {
                "source_record_ids": [
                    "11111111-1111-4111-8111-111111111111",
                    "22222222-2222-4222-8222-222222222222"
                ],
                "name": "python-test-convention",
                "description": "项目使用 pytest 运行测试",
                "type": "project",
                "body": "修改 Python 代码后，先运行目标 pytest。"
            }
        ]

    不接受：

    1. Markdown 代码块；
    2. JSON 前后的解释文字；
    3. 非数组顶层结构；
    4. 缺少或增加字段；
    5. 非 UUID 来源记录；
    6. 没有来源记录的“新记忆”；
    7. 超出数量上限的结果。
    """

    if not isinstance(response_text, str):
        raise TypeError("Consolidation 响应必须是字符串")

    normalized_response = response_text.strip()

    if not normalized_response:
        raise ValueError("Consolidation 响应不能为空")

    try:
        decoded_value = json.loads(normalized_response)
    except json.JSONDecodeError as error:
        raise ValueError("Consolidation 响应不是合法 JSON") from error

    if not isinstance(decoded_value, list):
        raise TypeError("Consolidation 响应顶层必须是 JSON 数组")

    if len(decoded_value) > MAX_CONSOLIDATED_MEMORY_RECORDS:
        raise ValueError(
            "Consolidation 结果数量超过上限："
            f"{len(decoded_value)} > "
            f"{MAX_CONSOLIDATED_MEMORY_RECORDS}"
        )

    drafts: list[ConsolidatedMemoryDraft] = []

    for draft_index, raw_draft in enumerate(decoded_value):
        if not isinstance(raw_draft, dict):
            raise TypeError(
                "Consolidation 结果必须是 JSON 对象："
                f"index={draft_index}"
            )

        actual_fields = frozenset(raw_draft)

        missing_fields = CONSOLIDATED_MEMORY_JSON_FIELDS - actual_fields
        extra_fields = actual_fields - CONSOLIDATED_MEMORY_JSON_FIELDS

        if missing_fields:
            raise ValueError(
                "Consolidation 结果缺少字段："
                f"index={draft_index}, "
                f"fields={sorted(missing_fields)}"
            )

        if extra_fields:
            raise ValueError(
                "Consolidation 结果包含未允许字段："
                f"index={draft_index}, "
                f"fields={sorted(extra_fields)}"
            )

        raw_source_record_ids = raw_draft["source_record_ids"]

        if not isinstance(raw_source_record_ids, list):
            raise TypeError(
                "source_record_ids 必须是 JSON 数组："
                f"index={draft_index}"
            )

        source_record_ids = tuple(
            normalize_source_record_id(
                raw_source_record_id,
                draft_index=draft_index,
                source_index=source_index,
            )
            for source_index, raw_source_record_id in enumerate(
                raw_source_record_ids
            )
        )

        candidate = MemoryCandidate(
            name=raw_draft["name"],
            description=raw_draft["description"],
            memory_type=cast(
                MemoryType,
                raw_draft["type"],
            ),
            body=raw_draft["body"],
            # Consolidation 处理的都是已经进入长期存储的内容。
            # 模型无权把结果标记为其他 scope。
            scope="persistent",
        )

        drafts.append(
            ConsolidatedMemoryDraft(
                source_record_ids=source_record_ids,
                candidate=candidate,
            )
        )

    return tuple(drafts)


def validate_consolidation_coverage(
    drafts: tuple[ConsolidatedMemoryDraft, ...],
    existing_records: tuple[MemoryRecord, ...],
) -> None:
    """
    验证 Consolidation 计划是否完整覆盖现有记录。

    核心不变量：

    1. 每一条旧记录必须恰好出现一次；
    2. 不允许引用不存在的 record_id；
    3. 不允许同一条旧记录出现在多个结果中；
    4. 整理结果数量不能多于输入记录数量；
    5. 有旧记录时，模型不能返回空计划。

    这样可以避免模型因为遗漏某个 JSON 对象，
    导致一条长期记忆被静默删除。
    """

    if not isinstance(drafts, tuple):
        raise TypeError("drafts 必须是 tuple")

    if not isinstance(existing_records, tuple):
        raise TypeError("existing_records 必须是 tuple")

    if any(
        not isinstance(draft, ConsolidatedMemoryDraft)
        for draft in drafts
    ):
        raise TypeError("drafts 中存在非法对象")

    if any(
        not isinstance(record, MemoryRecord)
        for record in existing_records
    ):
        raise TypeError("existing_records 中存在非法对象")

    existing_record_ids = {
        record.record_id
        for record in existing_records
    }

    if not existing_records:
        if drafts:
            raise ValueError("没有现有 Memory 时不能产生 Consolidation 结果")

        return

    if not drafts:
        raise ValueError("Consolidation 计划不能遗漏全部现有记录")

    if len(drafts) > len(existing_records):
        raise ValueError(
            "Consolidation 结果数量不能超过输入记录数量："
            f"{len(drafts)} > "
            f"{len(existing_records)}"
        )

    covered_record_ids: set[str] = set()

    for draft in drafts:
        for source_record_id in draft.source_record_ids:
            if source_record_id not in existing_record_ids:
                raise ValueError(
                    "Consolidation 引用了不存在的 Memory："
                    f"{source_record_id}"
                )

            if source_record_id in covered_record_ids:
                raise ValueError(
                    "同一条 Memory 被多个 Consolidation 结果重复引用："
                    f"{source_record_id}"
                )

            covered_record_ids.add(source_record_id)

    missing_record_ids = existing_record_ids - covered_record_ids

    if missing_record_ids:
        raise ValueError(
            "Consolidation 计划遗漏现有 Memory："
            + ", ".join(sorted(missing_record_ids))
        )

def select_consolidation_survivor(
    source_records: tuple[MemoryRecord, ...],
) -> MemoryRecord:
    """
    从一组合并来源中确定性地选择幸存记录。

    模型只负责判断哪些内容应该合并，
    不能决定哪一个 record_id 成为最终永久身份。
    """

    if not isinstance(source_records, tuple):
        raise TypeError("source_records 必须是 tuple")

    if not source_records:
        raise ValueError("source_records 不能为空")

    if any(
        not isinstance(record, MemoryRecord)
        for record in source_records
    ):
        raise TypeError("source_records 中存在非法对象")

    return max(
        source_records,
        key=lambda record: (
            record.updated_at,
            record.revision,
            record.record_id,
        ),
    )


def memory_record_content(
    record: MemoryRecord,
) -> tuple[str, str, MemoryType, str]:
    """提取用于比较的 Memory 业务内容。"""

    if not isinstance(record, MemoryRecord):
        raise TypeError("record 必须是 MemoryRecord")

    return (
        record.name,
        record.description,
        record.memory_type,
        record.body,
    )


def candidate_content(
    candidate: MemoryCandidate,
) -> tuple[str, str, MemoryType, str]:
    """提取用于比较的候选业务内容。"""

    if not isinstance(candidate, MemoryCandidate):
        raise TypeError("candidate 必须是 MemoryCandidate")

    return (
        candidate.name,
        candidate.description,
        candidate.memory_type,
        candidate.body,
    )


def build_consolidated_records(
    drafts: tuple[ConsolidatedMemoryDraft, ...],
    existing_records: tuple[MemoryRecord, ...],
) -> tuple[MemoryRecord, ...]:
    """
    根据已验证草稿构造 Consolidation 后的最终记录集合。

    这是纯计算阶段：

    1. 不读取文件；
    2. 不写入文件；
    3. 不删除文件；
    4. 不重建索引；
    5. 输入对象不会被修改。

    返回值表示下一阶段希望持久化的完整状态。
    """

    # 在进行任何计算前，再次验证完整覆盖关系。
    validate_consolidation_coverage(
        drafts,
        existing_records,
    )

    existing_by_id = {
        record.record_id: record
        for record in existing_records
    }

    consolidated_records: list[MemoryRecord] = []

    for draft in drafts:
        # Consolidation 模型和 Extraction 模型一样不可信。
        #
        # 即使旧记录都已经通过准入，
        # 模型在整理时仍可能错误地产生临时要求或敏感信息。
        if contains_temporary_marker(draft.candidate):
            raise ValueError(
                "Consolidation 结果包含临时任务信息："
                f"{draft.candidate.name}"
            )

        if contains_sensitive_content(draft.candidate):
            raise ValueError(
                "Consolidation 结果包含疑似敏感信息："
                f"{draft.candidate.name}"
            )

        # 按模型声明的来源 ID 取回真实记录。
        #
        # coverage 校验已经确保这些 ID 都存在，
        # 因此这里不应该出现 KeyError。
        source_records = tuple(
            existing_by_id[source_record_id]
            for source_record_id in draft.source_record_ids
        )

        survivor = select_consolidation_survivor(source_records)

        # 防止模型没有真正合并重复内容，
        # 反而输出两条仍然重复的结果。
        if is_duplicate_candidate(
            draft.candidate,
            consolidated_records,
        ):
            raise ValueError(
                "Consolidation 结果之间仍然存在重复内容："
                f"{draft.candidate.name}"
            )

        old_content = memory_record_content(survivor)
        new_content = candidate_content(draft.candidate)

        # 两种情况需要生成新 revision：
        #
        # 1. 模型规范化或修订了内容；
        # 2. 即使正文没变，本次也实际合并了多条记录。
        #
        # 第二种情况下 revision 增加，
        # 用于表达这条记录发生过一次有意义的整理。
        has_content_change = old_content != new_content
        has_merge = len(source_records) > 1

        if not has_content_change and not has_merge:
            # 单条来源且内容完全没变：
            # 直接复用旧记录，避免产生无意义 revision。
            consolidated_record = survivor
        else:
            # dataclasses.replace 会重新调用
            # MemoryRecord.__post_init__，
            # 因此整理后的字段仍然经过完整领域校验。
            consolidated_record = replace(
                survivor,
                name=draft.candidate.name,
                description=draft.candidate.description,
                memory_type=draft.candidate.memory_type,
                body=draft.candidate.body,
                revision=survivor.revision + 1,
                updated_at=next_updated_at(survivor),
            )

        consolidated_records.append(consolidated_record)

    # 返回顺序继续遵循 FileMemoryStore.list_records()：
    # 最近更新的记录排在最前面。
    consolidated_records.sort(
        key=lambda record: (
            record.updated_at,
            record.record_id,
        ),
        reverse=True,
    )

    return tuple(consolidated_records)