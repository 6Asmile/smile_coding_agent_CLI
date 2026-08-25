"""Workflow 子 Agent Runner 边界及真实模型适配器。"""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any, Protocol

from coding_agent.workflows.errors import WorkflowInputError
from coding_agent.workflows.models import WorkflowAgentResult


class WorkflowAgentRunner(Protocol):
    """Workflow Runtime 只依赖该协议，不依赖具体模型供应商。"""

    def run(
        self,
        prompt: str,
        *,
        schema: dict[str, Any] | None,
        label: str,
    ) -> WorkflowAgentResult: ...


class CallbackWorkflowAgentRunner:
    """把同步回调包装成 Runner，主要用于测试和本地可信适配。"""

    def __init__(self, callback: Callable[[str, dict[str, Any] | None, str], Any]) -> None:
        self._callback = callback

    def run(
        self,
        prompt: str,
        *,
        schema: dict[str, Any] | None,
        label: str,
    ) -> WorkflowAgentResult:
        return WorkflowAgentResult(value=self._callback(prompt, schema, label))


class AnthropicWorkflowAgentRunner:
    """使用主 Agent 的 Anthropic 兼容客户端运行无工具子 Agent。"""

    def __init__(
        self,
        *,
        client: Any,
        model_id: str,
        max_tokens: int = 2048,
    ) -> None:
        self._client = client
        self._model_id = model_id
        self._max_tokens = max_tokens

    def run(
        self,
        prompt: str,
        *,
        schema: dict[str, Any] | None,
        label: str,
    ) -> WorkflowAgentResult:
        system_prompt = (
            "你是 Coding Agent Workflow Runtime 的隔离子 Agent。"
            "只处理调用方提供的材料，不访问工具或外部环境。"
        )
        if schema is not None:
            system_prompt += (
                "必须只返回一个符合以下 JSON Schema 的 JSON 对象，"
                "不要输出 Markdown 或解释：\n"
                + json.dumps(schema, ensure_ascii=False, sort_keys=True)
            )

        response = self._client.messages.create(
            model=self._model_id,
            max_tokens=self._max_tokens,
            system=system_prompt,
            messages=[{"role": "user", "content": prompt}],
        )
        text = "\n".join(
            block.text for block in response.content if getattr(block, "type", None) == "text"
        ).strip()
        if not text:
            raise WorkflowInputError(f"Workflow Agent {label!r} 没有返回文本")

        value: Any = text
        if schema is not None:
            try:
                value = json.loads(text)
            except json.JSONDecodeError:
                # 把原始文本交给 Runtime 的 Schema 校验与“一次修复重试”。
                # Runner 若在这里直接抛错，Runtime 就无法统一统计失败尝试。
                value = text

        usage = getattr(response, "usage", None)
        return WorkflowAgentResult(
            value=value,
            input_tokens=int(getattr(usage, "input_tokens", 0) or 0),
            output_tokens=int(getattr(usage, "output_tokens", 0) or 0),
        )
