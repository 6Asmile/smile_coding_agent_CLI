"""识别可以通过上下文压缩恢复的模型错误。"""

import json

from anthropic import (
    APIStatusError,
    RequestTooLargeError,
)

# 不同模型供应商对上下文超限使用的错误文案并不统一。
#
# 当前客户端使用 Anthropic 消息协议，
# 但底层供应商可能返回 Anthropic 或 OpenAI 风格的错误文本。
CONTEXT_LIMIT_ERROR_MARKERS = (
    "prompt is too long",
    "context window",
    "context length",
    "maximum context",
    "max context",
    "too many tokens",
    "input is too long",
    "input tokens exceed",
    "request exceeds the maximum",
)


def serialize_error_body(
    body: object | None,
) -> str:
    """把供应商错误体稳定转换为可检查文本。"""

    if body is None:
        return ""

    if isinstance(body, str):
        return body

    try:
        return json.dumps(
            body,
            ensure_ascii=False,
            sort_keys=True,
            default=str,
        )
    except (
        TypeError,
        ValueError,
    ):
        # 错误分类本身不能因为异常 body
        # 覆盖原始 API 异常。
        return str(body)


def is_context_limit_error(
    error: BaseException,
) -> bool:
    """
    判断异常是否属于可通过压缩恢复的上下文超限。

    只接受：
    1. HTTP 413 Request Too Large；
    2. HTTP 400 且错误正文明确提到上下文或 Token 超限。

    网络错误、鉴权错误、限流和服务端错误不能误判。
    """

    # SDK 对 HTTP 413 提供了独立异常类型。
    #
    # 对 Coding Agent 来说，历史消息过大是最常见原因，
    # 可以尝试通过强制摘要恢复一次。
    if isinstance(
        error,
        RequestTooLargeError,
    ):
        return True

    if not isinstance(
        error,
        APIStatusError,
    ):
        return False

    # 普通 401、403、429、5xx 等错误
    # 不能通过上下文摘要解决。
    if error.status_code != 400:
        return False

    error_text = " ".join(
        (
            str(error),
            serialize_error_body(
                getattr(
                    error,
                    "body",
                    None,
                )
            ),
        )
    ).lower()

    return any(
        marker in error_text
        for marker in (
            CONTEXT_LIMIT_ERROR_MARKERS
        )
    )