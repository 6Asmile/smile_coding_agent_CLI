"""提供 Memory 的候选选择与关键词降级召回。"""

import re
import unicodedata
from collections.abc import Iterable
from dataclasses import dataclass

from coding_agent.memory.index import MemoryIndexEntry

# 单次最多选择的 Memory 数量。
#
# 这是上下文预算的一部分，不能让选择器返回无限记录。
MAX_SELECTED_MEMORIES = 5

# 参与关键词选择的最大查询字符数。
#
# 超长用户输入只保留首尾内容：
# 1. 开头通常包含任务背景；
# 2. 末尾通常包含最终要求。
MAX_SELECTION_QUERY_CHARS = 4_000

# 单次查询最多保留的检索词数量。
MAX_SELECTION_TERMS = 64


@dataclass(
    frozen=True,
    slots=True,
)
class MemoryMatch:
    """一条被关键词选择器命中的 Memory 索引项。"""

    entry: MemoryIndexEntry

    # 分数只用于当前候选排序，
    # 不属于持久化 Memory 数据。
    score: int

    # 记录实际命中的规范化关键词，
    # 便于调试为什么某条记忆被召回。
    matched_terms: tuple[str, ...]


def normalize_search_text(
    value: str,
) -> str:
    """
    规范化参与检索的文本。

    NFKC 可以统一部分全角、半角和兼容字符，
    lower 用于消除英文大小写差异。
    """

    if not isinstance(value, str):
        raise TypeError("检索文本必须是字符串")

    return unicodedata.normalize(
        "NFKC",
        value,
    ).lower()


def limit_selection_query(
    query: str,
) -> str:
    """
    限制参与 Memory Selection 的查询长度。

    超长文本同时保留首部和尾部，
    避免只截取开头而丢失用户最后的明确要求。
    """

    normalized_query = normalize_search_text(query).strip()

    if not normalized_query:
        raise ValueError("Memory Selection 查询不能为空")

    if len(normalized_query) <= MAX_SELECTION_QUERY_CHARS:
        return normalized_query

    half_size = MAX_SELECTION_QUERY_CHARS // 2

    return normalized_query[:half_size] + " " + normalized_query[-half_size:]


def build_query_terms(
    query: str,
) -> tuple[str, ...]:
    """
    从用户查询中提取用于关键词降级选择的检索词。

    英文、数字和版本号按 token 提取；
    中文连续文本同时保留完整片段和二元词组。
    """

    normalized_query = limit_selection_query(query)

    terms: set[str] = set()

    # 匹配示例：
    # python
    # 3.12
    # deepseek-v4
    # memory_system
    latin_tokens = re.findall(
        r"[a-z0-9]+(?:[._+-][a-z0-9]+)*",
        normalized_query,
    )

    for token in latin_tokens:
        # 单个普通字符通常没有区分度。
        if len(token) >= 2:
            terms.add(token)

    # 找出连续中文片段。
    chinese_sequences = re.findall(
        r"[\u4e00-\u9fff]+",
        normalized_query,
    )

    for sequence in chinese_sequences:
        if len(sequence) == 1:
            # 单个汉字噪声较大，当前基线版本不参与匹配。
            continue

        # 保留完整片段，精确命中时区分度较高。
        terms.add(sequence)

        # 中文没有天然空格，因此增加二元切分。
        #
        # 示例：
        # “项目版本” -> “项目”“目版”“版本”
        for index in range(len(sequence) - 1):
            terms.add(sequence[index : index + 2])

    # 优先保留更长、区分度更高的词。
    ordered_terms = sorted(
        terms,
        key=lambda item: (
            -len(item),
            item,
        ),
    )

    return tuple(ordered_terms[:MAX_SELECTION_TERMS])


def score_memory_entry(
    entry: MemoryIndexEntry,
    *,
    query_terms: tuple[str, ...],
) -> MemoryMatch | None:
    """
    计算一条 Memory Index 与当前查询的关键词相关分数。

    字段权重：
    1. name 命中：6 分；
    2. description 命中：3 分；
    3. memory_type 命中：1 分。

    Selection 阶段不读取正文，因此不会在 body 上匹配。
    """

    if not isinstance(entry, MemoryIndexEntry):
        raise TypeError("entry 必须是 MemoryIndexEntry")

    normalized_name = normalize_search_text(entry.name)
    normalized_description = normalize_search_text(entry.description)
    normalized_type = normalize_search_text(entry.memory_type)

    score = 0
    matched_terms: list[str] = []

    for term in query_terms:
        term_matched = False

        if term in normalized_name:
            score += 6
            term_matched = True

        if term in normalized_description:
            score += 3
            term_matched = True

        if term == normalized_type:
            score += 1
            term_matched = True

        if term_matched:
            matched_terms.append(term)

    if score == 0:
        return None

    return MemoryMatch(
        entry=entry,
        score=score,
        matched_terms=tuple(matched_terms),
    )


def select_memories_by_keywords(
    entries: Iterable[MemoryIndexEntry],
    *,
    query: str,
    limit: int = MAX_SELECTED_MEMORIES,
) -> tuple[MemoryMatch, ...]:
    """
    使用确定性关键词规则选择相关 Memory。

    这是模型选择失败时的 fallback，
    同时也是可以离线稳定验证的基线实现。
    """

    # bool 是 int 的子类，因此不能使用 isinstance(limit, int)。
    if type(limit) is not int:
        raise TypeError("Memory Selection limit 必须是整数")

    if not 1 <= limit <= MAX_SELECTED_MEMORIES:
        raise ValueError(f"Memory Selection limit 必须位于 1 到 {MAX_SELECTED_MEMORIES} 之间")

    query_terms = build_query_terms(query)

    matches: list[MemoryMatch] = []

    for entry in entries:
        match = score_memory_entry(
            entry,
            query_terms=query_terms,
        )

        if match is not None:
            matches.append(match)

    # Python 的 sort 是稳定排序。
    #
    # 分三次排序可以清晰表达优先级：
    # 1. 分数降序；
    # 2. 更新时间降序；
    # 3. record_id 升序作为最终稳定排序键。
    matches.sort(
        key=lambda item: item.entry.record_id,
    )
    matches.sort(
        key=lambda item: item.entry.updated_at,
        reverse=True,
    )
    matches.sort(
        key=lambda item: item.score,
        reverse=True,
    )

    return tuple(matches[:limit])
