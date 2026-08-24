"""为 Memory Extraction 构造受预算限制的对话快照。"""

import json
from collections.abc import Mapping
from typing import Any

# Extraction 只观察最近的有限数量消息。
#
# 这里统计的是筛选后的 user / assistant 文本消息，
# 不统计没有文本的 tool_use 和 tool_result 协议消息。
MAX_EXTRACTION_DIALOGUE_MESSAGES = 12


# 单条消息最多进入 Extraction Snapshot 的字符数。
#
# 防止一次超长用户输入或模型回答占满全部提取上下文。
MAX_EXTRACTION_MESSAGE_CHARS = 2_000


# 整个对话快照最多允许的字符数。
#
# 这个预算包含 JSON 结构、role 字段和文本内容。
MAX_EXTRACTION_DIALOGUE_CHARS = 8_000


# Extraction 只需要观察用户与主 Agent 的自然语言交流。
#
# tool_result 中的文件正文、命令输出等内容不会直接进入长期记忆提取器。
EXTRACTION_DIALOGUE_ROLES: frozenset[str] = frozenset(
    {
        "user",
        "assistant",
    }
)


def validate_positive_int(
    value: int,
    *,
    field_name: str,
    maximum: int,
) -> int:
    """
    校验有上限的正整数参数。

    bool 是 int 的子类，因此必须使用 type(value) is int。
    """

    if type(value) is not int:
        raise TypeError(f"{field_name} 必须是整数")

    if value < 1:
        raise ValueError(f"{field_name} 必须大于或等于 1")

    if value > maximum:
        raise ValueError(f"{field_name} 不能超过 {maximum}")

    return value


def text_from_content_block(
    block: object,
) -> str:
    """
    从一块消息内容中提取纯文本。

    同时兼容：
    1. Anthropic SDK 返回的 TextBlock 对象；
    2. 测试和持久化时使用的字典形式；
    3. 普通字符串。

    tool_use、tool_result 等非 text 块返回空字符串。
    """

    if isinstance(block, str):
        return block

    if isinstance(block, Mapping):
        block_type = block.get("type")

        if block_type != "text":
            return ""

        block_text = block.get("text")

        return block_text if isinstance(block_text, str) else ""

    block_type = getattr(
        block,
        "type",
        None,
    )

    if block_type != "text":
        return ""

    block_text = getattr(
        block,
        "text",
        None,
    )

    return block_text if isinstance(block_text, str) else ""


def text_from_message(
    message: Mapping[str, Any],
) -> str:
    """
    从一条消息中提取自然语言文本。

    不把 tool_use 或 tool_result 的结构化内容转换成文本，
    避免把文件正文、命令输出和外部数据直接写入长期记忆。
    """

    if not isinstance(message, Mapping):
        raise TypeError("message 必须是 Mapping")

    content = message.get("content", "")

    if isinstance(content, str):
        return content.strip()

    if not isinstance(content, list | tuple):
        return ""

    text_parts = [text for block in content if (text := text_from_content_block(block).strip())]

    return "\n".join(text_parts).strip()


def truncate_extraction_message(
    text: str,
    *,
    max_chars: int,
) -> str:
    """
    截断单条 Extraction 消息。

    截断标记是 Harness 生成的，
    让模型知道它看到的不是完整消息。
    """

    if not isinstance(text, str):
        raise TypeError("text 必须是字符串")

    validated_max_chars = validate_positive_int(
        max_chars,
        field_name="max_chars",
        maximum=MAX_EXTRACTION_MESSAGE_CHARS,
    )

    normalized_text = text.strip()

    if len(normalized_text) <= validated_max_chars:
        return normalized_text

    truncation_marker = "\n...[消息内容已截断]"

    available_chars = validated_max_chars - len(truncation_marker)

    if available_chars < 1:
        # 正常默认配置不会进入这里，
        # 但函数仍需要处理极小测试预算。
        return normalized_text[:validated_max_chars]

    return normalized_text[:available_chars] + truncation_marker


def serialize_dialogue_entries(
    entries: list[dict[str, str]],
) -> str:
    """把筛选后的对话条目序列化成确定性的 JSON。"""

    return json.dumps(
        entries,
        ensure_ascii=False,
        separators=(",", ":"),
    )


def build_memory_extraction_dialogue(
    messages: list[dict[str, Any]],
    *,
    max_messages: int = MAX_EXTRACTION_DIALOGUE_MESSAGES,
    max_message_chars: int = MAX_EXTRACTION_MESSAGE_CHARS,
    max_dialogue_chars: int = MAX_EXTRACTION_DIALOGUE_CHARS,
) -> str:
    """
    构造供 Memory Extraction 模型观察的对话快照。

    规则：
    1. 只保留 user / assistant 消息；
    2. 只保留 text 内容块；
    3. 每条消息执行独立字符预算；
    4. 最多保留最近 max_messages 条有效文本消息；
    5. 超出总预算时优先删除最旧消息；
    6. 没有有效文本时返回空字符串。
    """

    if not isinstance(messages, list):
        raise TypeError("messages 必须是列表")

    validated_max_messages = validate_positive_int(
        max_messages,
        field_name="max_messages",
        maximum=MAX_EXTRACTION_DIALOGUE_MESSAGES,
    )

    validated_max_message_chars = validate_positive_int(
        max_message_chars,
        field_name="max_message_chars",
        maximum=MAX_EXTRACTION_MESSAGE_CHARS,
    )

    validated_max_dialogue_chars = validate_positive_int(
        max_dialogue_chars,
        field_name="max_dialogue_chars",
        maximum=MAX_EXTRACTION_DIALOGUE_CHARS,
    )

    dialogue_entries_reversed: list[dict[str, str]] = []

    # 从后向前寻找最近的有效自然语言消息。
    #
    # 不能先 messages[-max_messages:] 再过滤，
    # 否则中间大量 tool_result 会挤掉真正的用户消息。
    for message in reversed(messages):
        if not isinstance(message, Mapping):
            raise TypeError("messages 中的元素必须是 Mapping")

        role = message.get("role")

        if role not in EXTRACTION_DIALOGUE_ROLES:
            continue

        message_text = text_from_message(message)

        if not message_text:
            continue

        dialogue_entries_reversed.append(
            {
                "role": role,
                "text": truncate_extraction_message(
                    message_text,
                    max_chars=validated_max_message_chars,
                ),
            }
        )

        if len(dialogue_entries_reversed) == validated_max_messages:
            break

    if not dialogue_entries_reversed:
        return ""

    # 恢复为正常时间顺序。
    dialogue_entries = list(reversed(dialogue_entries_reversed))

    serialized_dialogue = serialize_dialogue_entries(dialogue_entries)

    # 超过总预算时优先删除最旧的对话，
    # 保留距离任务结束最近的信息。
    while len(serialized_dialogue) > validated_max_dialogue_chars and len(dialogue_entries) > 1:
        dialogue_entries.pop(0)

        serialized_dialogue = serialize_dialogue_entries(dialogue_entries)

    # 即使只剩一条消息，调用方也可能传入很小的测试预算。
    #
    # 不能直接切割 JSON 字符串，否则会生成非法 JSON。
    if len(serialized_dialogue) > validated_max_dialogue_chars:
        single_entry = dialogue_entries[0]

        json_overhead = len(
            serialize_dialogue_entries(
                [
                    {
                        "role": single_entry["role"],
                        "text": "",
                    }
                ]
            )
        )

        available_text_chars = validated_max_dialogue_chars - json_overhead

        if available_text_chars < 1:
            return ""

        dialogue_entries[0]["text"] = single_entry["text"][:available_text_chars]

        serialized_dialogue = serialize_dialogue_entries(dialogue_entries)

    if len(serialized_dialogue) > validated_max_dialogue_chars:
        raise RuntimeError("Memory Extraction 对话快照仍然超过字符预算")

    return serialized_dialogue
