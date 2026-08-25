"""S16 Workflow Runtime 测试夹具。"""

from __future__ import annotations

import threading
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest

from coding_agent.workflows import (
    WorkflowAgentResult,
    WorkflowDefinition,
    WorkflowMetadata,
    WorkflowRegistry,
    WorkflowRuntime,
    WorkflowStore,
)


class SequenceRunner:
    """按顺序返回结果或抛出异常的可观察假 Runner。"""

    def __init__(self, outcomes: Sequence[Any]) -> None:
        self._outcomes = list(outcomes)
        self.calls: list[dict[str, Any]] = []
        self._lock = threading.Lock()

    def run(
        self,
        prompt: str,
        *,
        schema: dict[str, Any] | None,
        label: str,
    ) -> WorkflowAgentResult:
        with self._lock:
            self.calls.append(
                {
                    "prompt": prompt,
                    "schema": schema,
                    "label": label,
                }
            )
            if not self._outcomes:
                raise AssertionError("Fake Runner 收到超出预期的调用")
            outcome = self._outcomes.pop(0)
        if isinstance(outcome, BaseException):
            raise outcome
        if isinstance(outcome, WorkflowAgentResult):
            return outcome
        return WorkflowAgentResult(value=outcome)


class TrackingRunner:
    """记录真实并行度的线程安全假 Runner。"""

    def __init__(self, *, delay_seconds: float = 0.03) -> None:
        self.delay_seconds = delay_seconds
        self.calls = 0
        self.active = 0
        self.max_active = 0
        self._lock = threading.Lock()

    def run(
        self,
        prompt: str,
        *,
        schema: dict[str, Any] | None,
        label: str,
    ) -> WorkflowAgentResult:
        del prompt, schema
        with self._lock:
            self.calls += 1
            self.active += 1
            self.max_active = max(self.max_active, self.active)
        try:
            time.sleep(self.delay_seconds)
            return WorkflowAgentResult(
                value={"label": label},
                input_tokens=1,
                output_tokens=1,
            )
        finally:
            with self._lock:
                self.active -= 1


@pytest.fixture
def workflow_store(tmp_path: Path) -> WorkflowStore:
    return WorkflowStore(tmp_path / ".workflows")


def create_registry(definition: WorkflowDefinition) -> WorkflowRegistry:
    registry = WorkflowRegistry()
    registry.register(definition)
    return registry


def create_runtime(
    *,
    definition: WorkflowDefinition,
    runner: Any,
    store: WorkflowStore,
    limits: Any = None,
) -> WorkflowRuntime:
    return WorkflowRuntime(
        registry=create_registry(definition),
        runner=runner,
        store=store,
        limits=limits,
    )


def create_metadata(
    *,
    name: str = "test-workflow",
    version: str = "1",
    description: str = "用于离线验证的可信固定工作流",
    input_schema: dict[str, Any] | None = None,
    output_schema: dict[str, Any] | None = None,
) -> WorkflowMetadata:
    return WorkflowMetadata(
        name=name,
        version=version,
        description=description,
        input_schema=input_schema
        or {
            "type": "object",
            "properties": {},
            "additionalProperties": False,
        },
        output_schema=output_schema,
    )
