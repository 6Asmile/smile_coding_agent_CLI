"""统一创建 Coding Agent 使用的模型客户端。"""

from anthropic import Anthropic

from coding_agent.config import get_settings


def create_model_client() -> Anthropic:
    """
    根据本地配置创建 Anthropic 协议客户端。

    主 Agent 和子 Agent 可以复用同一个创建方式，
    但各自仍然拥有独立的 messages 上下文。
    """

    settings = get_settings()

    return Anthropic(
        api_key=settings.anthropic_api_key,
        base_url=settings.anthropic_base_url,
        timeout=30.0,
        max_retries=0,
    )