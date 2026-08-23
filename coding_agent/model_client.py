"""统一创建 Coding Agent 使用的模型客户端。"""

from dataclasses import dataclass

from anthropic import Anthropic

from coding_agent.config import get_settings
from coding_agent.context.summary import (
    SummaryGenerator,
)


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

@dataclass(
    frozen=True,
    slots=True,
)
class AnthropicSummaryGenerator:
    """
    把 Anthropic 协议模型适配成 SummaryGenerator。

    当前 DeepSeek 接口兼容 Anthropic 消息协议，
    因此仍然通过同一个客户端调用。
    """

    client: Anthropic
    model_id: str

    def __call__(
        self,
        *,
        system_prompt: str,
        summary_input: str,
        max_tokens: int,
    ) -> str:
        """
        调用无工具模型生成上下文摘要。

        摘要节点只负责状态压缩，
        因此不注册 Coding Agent 工具，
        也不允许它执行文件操作。
        """

        response = self.client.messages.create(
            model=self.model_id,
            max_tokens=max_tokens,
            system=system_prompt,
            messages=[
                {
                    "role": "user",
                    "content": summary_input,
                }
            ],
            # 摘要是信息压缩任务，
            # 当前阶段不需要额外 Thinking。
            thinking={
                "type": "disabled",
            },
        )

        text_parts = [
            block.text
            for block in response.content
            if (
                getattr(
                    block,
                    "type",
                    None,
                )
                == "text"
                and isinstance(
                    getattr(
                        block,
                        "text",
                        None,
                    ),
                    str,
                )
            )
        ]

        # 是否允许空摘要，由 summary.py 的业务层决定。
        # 适配器这里只完成 SDK 响应到字符串的转换。
        return "\n".join(
            text_parts
        ).strip()


def create_summary_generator(
    *,
    client: Anthropic,
    model_id: str,
) -> SummaryGenerator:
    """创建满足 SummaryGenerator 协议的模型适配器。"""

    return AnthropicSummaryGenerator(
        client=client,
        model_id=model_id,
    )