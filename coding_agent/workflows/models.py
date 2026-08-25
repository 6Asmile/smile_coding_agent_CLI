"""S16 Workflow Runtime 的领域模型与可信定义。"""

from __future__ import annotations

import hashlib
import inspect
import json
import re
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from enum import StrEnum
from typing import TYPE_CHECKING, Any

from coding_agent.workflows.errors import WorkflowInputError

if TYPE_CHECKING:
    from coding_agent.workflows.runtime import WorkflowExecutionContext


WORKFLOW_NAME_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
WORKFLOW_VERSION_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._+-]{0,31}$")


class WorkflowStatus(StrEnum):
    """一次 Workflow Run 的互斥生命周期状态。"""

    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"


@dataclass(frozen=True, slots=True)
class WorkflowMetadata:
    """由宿主注册、模型不能覆盖的可信工作流元数据。"""

    name: str
    description: str
    version: str = "1"
    phases: tuple[str, ...] = ()
    input_schema: dict[str, Any] = field(
        default_factory=lambda: {
            "type": "object",
            "additionalProperties": True,
        }
    )
    output_schema: dict[str, Any] | None = None

    def __post_init__(self) -> None:
        if not WORKFLOW_NAME_PATTERN.fullmatch(self.name):
            raise WorkflowInputError("Workflow 名称必须是 1-64 位安全 slug")
        if not isinstance(self.description, str) or not self.description.strip():
            raise WorkflowInputError("Workflow description 不能为空")
        if not WORKFLOW_VERSION_PATTERN.fullmatch(self.version):
            raise WorkflowInputError("Workflow version 必须是 1-32 位安全版本号")
        if any(not isinstance(phase, str) or not phase.strip() for phase in self.phases):
            raise WorkflowInputError("Workflow phases 必须是非空字符串")
        if not isinstance(self.input_schema, dict):
            raise WorkflowInputError("Workflow input_schema 必须是对象")
        if self.input_schema.get("type") != "object":
            raise WorkflowInputError("Workflow input_schema 顶层 type 必须是 object")
        if self.output_schema is not None and not isinstance(self.output_schema, dict):
            raise WorkflowInputError("Workflow output_schema 必须是对象或 None")


WorkflowScript = Callable[
    ["WorkflowExecutionContext", dict[str, Any]],
    Awaitable[Any],
]


@dataclass(frozen=True, slots=True)
class WorkflowDefinition:
    """宿主可信 Registry 中的一项工作流定义。"""

    metadata: WorkflowMetadata
    script: WorkflowScript

    def __post_init__(self) -> None:
        if not callable(self.script):
            raise WorkflowInputError("Workflow script 必须可调用")

    @property
    def fingerprint(self) -> str:
        """生成恢复兼容性指纹，阻止新脚本误用旧 Journal。"""

        try:
            script_source = inspect.getsource(self.script)
        except (OSError, TypeError):
            script_source = (
                f"{getattr(self.script, '__module__', '')}:"
                f"{getattr(self.script, '__qualname__', repr(self.script))}"
            )
        payload = {
            "name": self.metadata.name,
            "version": self.metadata.version,
            "description": self.metadata.description,
            "phases": self.metadata.phases,
            "input_schema": self.metadata.input_schema,
            "output_schema": self.metadata.output_schema,
            "script": script_source,
        }
        encoded = json.dumps(
            payload,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()


@dataclass(frozen=True, slots=True)
class WorkflowAgentResult:
    """一次工作流子 Agent 调用的结构化结果与用量。"""

    value: Any
    input_tokens: int = 0
    output_tokens: int = 0


@dataclass(slots=True)
class WorkflowTask:
    """一次工作流运行的可持久化任务状态。"""

    run_id: str
    workflow_name: str
    workflow_version: str
    definition_fingerprint: str
    args: dict[str, Any]
    status: WorkflowStatus = WorkflowStatus.PENDING
    phase: str | None = None
    agent_calls: int = 0
    cache_hits: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    error: str | None = None
    events: list[dict[str, Any]] = field(default_factory=list)

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens

    def emit(self, event_type: str, **payload: Any) -> None:
        """记录可观察的工作流生命周期事件。"""

        self.events.append({"type": event_type, **payload})

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "workflow_name": self.workflow_name,
            "workflow_version": self.workflow_version,
            "definition_fingerprint": self.definition_fingerprint,
            "args": self.args,
            "status": self.status.value,
            "phase": self.phase,
            "agent_calls": self.agent_calls,
            "cache_hits": self.cache_hits,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "error": self.error,
            "events": list(self.events),
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> WorkflowTask:
        try:
            task = cls(
                run_id=str(payload["run_id"]),
                workflow_name=str(payload["workflow_name"]),
                workflow_version=str(payload["workflow_version"]),
                definition_fingerprint=str(payload["definition_fingerprint"]),
                args=dict(payload["args"]),
                status=WorkflowStatus(payload["status"]),
                phase=payload.get("phase"),
                agent_calls=int(payload.get("agent_calls", 0)),
                cache_hits=int(payload.get("cache_hits", 0)),
                input_tokens=int(payload.get("input_tokens", 0)),
                output_tokens=int(payload.get("output_tokens", 0)),
                error=payload.get("error"),
                events=list(payload.get("events", [])),
            )
        except (KeyError, TypeError, ValueError) as error:
            raise WorkflowInputError(f"Workflow 快照字段无效：{error}") from error

        if not WORKFLOW_NAME_PATTERN.fullmatch(task.workflow_name):
            raise WorkflowInputError("Workflow 快照名称无效")
        if not WORKFLOW_VERSION_PATTERN.fullmatch(task.workflow_version):
            raise WorkflowInputError("Workflow 快照版本无效")
        if not re.fullmatch(r"[0-9a-f]{64}", task.definition_fingerprint):
            raise WorkflowInputError("Workflow 定义指纹无效")
        if (
            min(
                task.agent_calls,
                task.cache_hits,
                task.input_tokens,
                task.output_tokens,
            )
            < 0
        ):
            raise WorkflowInputError("Workflow 计数不能为负数")
        return task


@dataclass(frozen=True, slots=True)
class WorkflowRunResult:
    """Workflow 工具返回给主 Agent 的稳定结果信封。"""

    task: WorkflowTask
    result: Any = None
    resumed: bool = False
    reused_completed_run: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "launched": {
                "run_id": self.task.run_id,
                "workflow_name": self.task.workflow_name,
                "resumed": self.resumed,
                "reused_completed_run": self.reused_completed_run,
            },
            "result": self.result,
            "task": self.task.to_dict(),
        }
