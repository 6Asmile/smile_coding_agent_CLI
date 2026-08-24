"""定义 Memory Extraction 的候选结构与严格解析规则。"""

import json
from dataclasses import dataclass
from typing import Literal, Protocol, cast

from coding_agent.memory.index import MemoryIndexEntry
from coding_agent.memory.models import (
    MEMORY_TYPES,
    MemoryType,
)

# 一次对话结束后，最多允许模型提出多少条候选记忆。
#
# 这是候选数量，不代表这些候选最终都会写入磁盘。
# 后续还要经过 scope、临时信息、重复内容等准入检查。
MAX_EXTRACTED_MEMORY_CANDIDATES = 5


# 限制模型生成字段的长度，避免：
# 1. 把整段对话错误地保存成一条 Memory；
# 2. 模型异常输出导致 Memory 无限膨胀；
# 3. 单条 Memory 占用过多后续上下文。
MAX_MEMORY_CANDIDATE_NAME_CHARS = 120
MAX_MEMORY_CANDIDATE_DESCRIPTION_CHARS = 500
MAX_MEMORY_CANDIDATE_BODY_CHARS = 4_000


# persistent：
#     可能对未来会话仍然有用，可以进入后续持久化准入流程。
#
# current_task：
#     只适用于当前任务，例如临时路径、本轮限制和当前执行状态，
#     必须在持久化前被拒绝。
MemoryScope = Literal[
    "persistent",
    "current_task",
]


MEMORY_SCOPES: frozenset[str] = frozenset(
    {
        "persistent",
        "current_task",
    }
)


class MemoryExtractorUnavailableError(RuntimeError):
    """
    Memory Extraction 模型暂时不可用。

    这是预期内的外部依赖失败：
    当前 Agent 的主要任务仍然可以成功完成，
    只是本轮不产生新的长期 Memory。
    """


class MemoryExtractor(Protocol):
    """定义 Memory Extraction 模型适配器的最小协议。"""

    def __call__(
        self,
        *,
        dialogue: str,
        existing_catalog: tuple[MemoryIndexEntry, ...],
    ) -> str:
        """
        根据受限对话快照生成原始 JSON 候选文本。

        适配器只负责模型调用和文本提取；
        JSON 结构校验由 parse_memory_candidates() 负责。
        """

        ...


# 模型 JSON 中只允许出现这些字段。
#
# 禁止额外字段可以尽早发现：
# 1. Prompt 与模型输出发生漂移；
# 2. 模型自行发明了 confidence、priority 等未定义语义；
# 3. 调用方误以为某个未经验证的字段已经受系统支持。
MEMORY_CANDIDATE_JSON_FIELDS: frozenset[str] = frozenset(
    {
        "name",
        "description",
        "type",
        "body",
        "scope",
    }
)


def normalize_candidate_text(
    value: str,
    *,
    field_name: str,
    max_chars: int,
    preserve_newlines: bool,
) -> str:
    """
    校验并规范化 Memory 候选中的文本字段。

    name 和 description 会进入索引，因此压缩连续空白；
    body 需要保留段落结构，因此只去除首尾空白。
    """

    if not isinstance(value, str):
        raise TypeError(f"{field_name} 必须是字符串")

    if type(max_chars) is not int:
        raise TypeError("max_chars 必须是整数")

    if max_chars < 1:
        raise ValueError("max_chars 必须大于或等于 1")

    if preserve_newlines:
        normalized_value = value.strip()
    else:
        normalized_value = " ".join(value.split())

    if not normalized_value:
        raise ValueError(f"{field_name} 不能为空")

    if len(normalized_value) > max_chars:
        raise ValueError(f"{field_name} 超过最大字符数：{len(normalized_value)} > {max_chars}")

    return normalized_value


@dataclass(
    frozen=True,
    slots=True,
)
class MemoryCandidate:
    """
    Extraction 模型提出的一条候选记忆。

    注意：
    MemoryCandidate 还不是 MemoryRecord。

    Candidate 表示“模型认为可能值得保存的信息”；
    Record 表示“已经通过准入检查并获得永久身份的信息”。
    """

    name: str
    description: str
    memory_type: MemoryType
    body: str
    scope: MemoryScope

    def __post_init__(self) -> None:
        """在候选对象创建时执行完整运行时校验。"""

        normalized_name = normalize_candidate_text(
            self.name,
            field_name="name",
            max_chars=MAX_MEMORY_CANDIDATE_NAME_CHARS,
            preserve_newlines=False,
        )

        normalized_description = normalize_candidate_text(
            self.description,
            field_name="description",
            max_chars=MAX_MEMORY_CANDIDATE_DESCRIPTION_CHARS,
            preserve_newlines=False,
        )

        normalized_body = normalize_candidate_text(
            self.body,
            field_name="body",
            max_chars=MAX_MEMORY_CANDIDATE_BODY_CHARS,
            preserve_newlines=True,
        )

        if not isinstance(self.memory_type, str):
            raise TypeError("memory_type 必须是字符串")

        normalized_memory_type = self.memory_type.strip()

        if normalized_memory_type not in MEMORY_TYPES:
            raise ValueError(f"不支持的 Memory 类型：{normalized_memory_type}")

        if not isinstance(self.scope, str):
            raise TypeError("scope 必须是字符串")

        normalized_scope = self.scope.strip()

        if normalized_scope not in MEMORY_SCOPES:
            raise ValueError(f"不支持的 Memory scope：{normalized_scope}")

        # frozen=True 禁止普通赋值，因此使用 object.__setattr__
        # 保存规范化后的值。
        object.__setattr__(
            self,
            "name",
            normalized_name,
        )
        object.__setattr__(
            self,
            "description",
            normalized_description,
        )
        object.__setattr__(
            self,
            "memory_type",
            cast(
                MemoryType,
                normalized_memory_type,
            ),
        )
        object.__setattr__(
            self,
            "body",
            normalized_body,
        )
        object.__setattr__(
            self,
            "scope",
            cast(
                MemoryScope,
                normalized_scope,
            ),
        )


def parse_memory_candidates(
    response_text: str,
) -> tuple[MemoryCandidate, ...]:
    """
    严格解析 Extraction 模型返回的 JSON 候选数组。

    合法格式：

        [
            {
                "name": "python-test-convention",
                "description": "项目使用 pytest 运行 Python 测试",
                "type": "project",
                "body": "修改 Python 代码后先运行目标 pytest。",
                "scope": "persistent"
            }
        ]

    不接受：
    1. Markdown 代码块；
    2. JSON 前后的解释文字；
    3. 非数组顶层结构；
    4. 缺少字段；
    5. 额外字段；
    6. 超过候选数量上限的结果。
    """

    if not isinstance(response_text, str):
        raise TypeError("Memory Extraction 响应必须是字符串")

    normalized_response = response_text.strip()

    if not normalized_response:
        raise ValueError("Memory Extraction 响应不能为空")

    try:
        decoded_value = json.loads(normalized_response)
    except json.JSONDecodeError as error:
        raise ValueError("Memory Extraction 响应不是合法 JSON") from error

    if not isinstance(decoded_value, list):
        raise TypeError("Memory Extraction 响应顶层必须是 JSON 数组")

    if len(decoded_value) > MAX_EXTRACTED_MEMORY_CANDIDATES:
        raise ValueError(
            "Memory Extraction 候选数量超过上限："
            f"{len(decoded_value)} > "
            f"{MAX_EXTRACTED_MEMORY_CANDIDATES}"
        )

    candidates: list[MemoryCandidate] = []

    for candidate_index, raw_candidate in enumerate(decoded_value):
        if not isinstance(raw_candidate, dict):
            raise TypeError(f"Memory 候选必须是 JSON 对象：index={candidate_index}")

        actual_fields = frozenset(raw_candidate)

        missing_fields = MEMORY_CANDIDATE_JSON_FIELDS - actual_fields

        extra_fields = actual_fields - MEMORY_CANDIDATE_JSON_FIELDS

        if missing_fields:
            raise ValueError(
                f"Memory 候选缺少字段：index={candidate_index}, fields={sorted(missing_fields)}"
            )

        if extra_fields:
            raise ValueError(
                f"Memory 候选包含未允许字段：index={candidate_index}, fields={sorted(extra_fields)}"
            )

        candidates.append(
            MemoryCandidate(
                name=raw_candidate["name"],
                description=raw_candidate["description"],
                memory_type=raw_candidate["type"],
                body=raw_candidate["body"],
                scope=raw_candidate["scope"],
            )
        )

    return tuple(candidates)
