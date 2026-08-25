"""Workflow Runtime 与同步 Tool Handler 之间的宿主适配层。"""

from __future__ import annotations

import asyncio
import json
from collections.abc import Coroutine
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from coding_agent.workflows.builtins import create_default_workflow_registry
from coding_agent.workflows.models import WorkflowRunResult, WorkflowStatus
from coding_agent.workflows.runners import AnthropicWorkflowAgentRunner
from coding_agent.workflows.runtime import WorkflowLimits, WorkflowRuntime
from coding_agent.workflows.storage import WorkflowStore


def run_coroutine_blocking[T](coroutine: Coroutine[Any, Any, T]) -> T:
    """从同步工具边界安全运行协程，兼容未来已有 Event Loop 的宿主。"""

    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coroutine)

    # 已有 Event Loop 时不能在当前线程再次 asyncio.run()。
    # 教学 CLI 使用独立线程桥接；生产服务更适合让异步 Host 直接 await Runtime。
    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="workflow-bridge") as pool:
        return pool.submit(asyncio.run, coroutine).result()


class WorkflowService:
    """为 Tool Handler 提供稳定的同步调用和目录能力。"""

    def __init__(self, runtime: WorkflowRuntime) -> None:
        self.runtime = runtime

    def call(self, tool_input: dict[str, Any]) -> tuple[str, bool]:
        result = run_coroutine_blocking(
            self.runtime.run(
                tool_input["name"],
                args=tool_input.get("args"),
                resume_from_run_id=tool_input.get("resume_from_run_id"),
            )
        )
        return self.render_result(result), result.task.status is WorkflowStatus.FAILED

    def catalog_text(self) -> str:
        return self.runtime.registry.catalog_text()

    @staticmethod
    def render_result(result: WorkflowRunResult) -> str:
        return json.dumps(result.to_dict(), ensure_ascii=False, indent=2)


def create_default_workflow_service(
    *,
    client: Any,
    model_id: str,
    root: Path,
    limits: WorkflowLimits | None = None,
) -> WorkflowService:
    """组装真实模型 Runner、可信 Registry、Store 与 Runtime。"""

    runtime = WorkflowRuntime(
        registry=create_default_workflow_registry(),
        runner=AnthropicWorkflowAgentRunner(
            client=client,
            model_id=model_id,
        ),
        store=WorkflowStore(root),
        limits=limits,
    )
    return WorkflowService(runtime)
