"""可恢复、有预算边界的异步 Workflow Runtime。"""

from __future__ import annotations

import asyncio
import json
import re
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from time import monotonic
from typing import Any, TypeVar

from coding_agent.workflows.errors import (
    WorkflowConflictError,
    WorkflowInputError,
)
from coding_agent.workflows.models import (
    WorkflowAgentResult,
    WorkflowDefinition,
    WorkflowRunResult,
    WorkflowStatus,
    WorkflowTask,
)
from coding_agent.workflows.registry import WorkflowRegistry
from coding_agent.workflows.runners import WorkflowAgentRunner
from coding_agent.workflows.schema import validate_json_value
from coding_agent.workflows.storage import (
    MISSING,
    WorkflowJournal,
    WorkflowStore,
    stable_call_key,
)

T = TypeVar("T")
STEP_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")


@dataclass(frozen=True, slots=True)
class WorkflowLimits:
    """一次 Workflow Run 的硬资源上限。"""

    max_concurrency: int = 4
    max_agent_calls: int = 32
    max_total_tokens: int = 80_000
    timeout_seconds: float = 300.0
    max_nested_depth: int = 1

    def __post_init__(self) -> None:
        for name, value in {
            "max_concurrency": self.max_concurrency,
            "max_agent_calls": self.max_agent_calls,
            "max_total_tokens": self.max_total_tokens,
            "max_nested_depth": self.max_nested_depth,
        }.items():
            if not isinstance(value, int) or isinstance(value, bool) or value < 1:
                raise WorkflowInputError(f"{name} 必须是正整数")
        if (
            not isinstance(self.timeout_seconds, int | float)
            or isinstance(self.timeout_seconds, bool)
            or self.timeout_seconds <= 0
        ):
            raise WorkflowInputError("timeout_seconds 必须是正数")


class WorkflowExecutionContext:
    """可信工作流脚本可使用的有限编排原语。"""

    def __init__(
        self,
        *,
        runtime: WorkflowRuntime,
        task: WorkflowTask,
        journal: WorkflowJournal,
        definition: WorkflowDefinition,
        semaphore: asyncio.Semaphore,
        state_lock: asyncio.Lock,
        seen_step_paths: set[str],
        deadline: float,
        workflow_path: str,
        depth: int = 0,
    ) -> None:
        self._runtime = runtime
        self.task = task
        self.journal = journal
        self.definition = definition
        self._semaphore = semaphore
        self._state_lock = state_lock
        self._seen_step_paths = seen_step_paths
        self._deadline = deadline
        self.workflow_path = workflow_path
        self.depth = depth

    def phase(self, title: str) -> None:
        """设置当前阶段；同名阶段重复设置是幂等的。"""

        if not isinstance(title, str) or not title.strip():
            raise WorkflowInputError("Workflow phase 不能为空")
        normalized = title.strip()
        if self.definition.metadata.phases and normalized not in self.definition.metadata.phases:
            raise WorkflowInputError(f"Workflow phase 未在可信元数据中声明：{normalized}")
        if self.task.phase == normalized:
            return
        self.task.phase = normalized
        self.task.emit("task_progress", progress_type="phase", title=normalized)
        self._runtime.store.save_task(self.task)

    def log(self, message: str) -> None:
        """记录结构化进度日志，不把日志当作模型证据。"""

        if not isinstance(message, str) or not message.strip():
            raise WorkflowInputError("Workflow log 不能为空")
        self.task.emit(
            "task_progress",
            progress_type="log",
            message=message.strip(),
        )
        self._runtime.store.save_task(self.task)

    async def agent(
        self,
        prompt: str,
        *,
        step_id: str,
        schema: dict[str, Any] | None = None,
        label: str | None = None,
        phase: str | None = None,
    ) -> Any:
        """执行一个有稳定步骤地址、可 Journal 恢复的隔离模型调用。"""

        if not isinstance(prompt, str) or not prompt.strip():
            raise WorkflowInputError("Workflow agent prompt 不能为空")
        if not isinstance(step_id, str) or not STEP_ID_PATTERN.fullmatch(step_id):
            raise WorkflowInputError("Workflow agent step_id 必须是安全 slug")
        display_label = step_id if label is None else label.strip()
        if not display_label:
            raise WorkflowInputError("Workflow agent label 不能为空")
        if schema is not None and not isinstance(schema, dict):
            raise WorkflowInputError("Workflow agent schema 必须是对象或 None")
        if phase is not None:
            self.phase(phase)

        step_path = f"{self.workflow_path}/{step_id}"
        if step_path in self._seen_step_paths:
            raise WorkflowInputError(
                f"同一次执行中 step_id 重复：{step_path}；重复业务动作必须使用不同的稳定步骤 ID"
            )
        self._seen_step_paths.add(step_path)

        key = stable_call_key(
            definition_fingerprint=self.definition.fingerprint,
            step_path=step_path,
            prompt=prompt,
            schema=schema,
        )
        cached = self.journal.cached(key)
        if cached is not MISSING:
            validation_error = validate_json_value(cached, schema) if schema is not None else None
            if validation_error:
                raise WorkflowInputError(
                    f"Workflow 缓存步骤 {step_path!r} 不符合当前 Schema：{validation_error}"
                )
            async with self._state_lock:
                self.task.cache_hits += 1
                self.task.emit(
                    "task_progress",
                    progress_type="workflow_agent",
                    step_id=step_path,
                    label=display_label,
                    status="cached",
                )
                self._runtime.store.save_task(self.task)
            return cached

        async with self._state_lock:
            self.task.emit(
                "task_progress",
                progress_type="workflow_agent",
                step_id=step_path,
                label=display_label,
                status="started",
            )
            self._runtime.store.save_task(self.task)

        try:
            result = await self._invoke_runner(
                prompt,
                schema=schema,
                label=display_label,
            )
            validation_error = (
                validate_json_value(result.value, schema) if schema is not None else None
            )
            if validation_error:
                retry_prompt = (
                    f"{prompt}\n\n上一次输出不符合 JSON Schema：{validation_error}。"
                    "请重新检查并只返回合法 JSON。"
                )
                result = await self._invoke_runner(
                    retry_prompt,
                    schema=schema,
                    label=display_label,
                )
                validation_error = validate_json_value(result.value, schema)
                if validation_error:
                    raise WorkflowInputError(
                        f"Workflow Agent {display_label!r} 重试后仍不符合 Schema："
                        f"{validation_error}"
                    )

            self.journal.record(key, result.value)
            async with self._state_lock:
                self.task.emit(
                    "task_progress",
                    progress_type="workflow_agent",
                    step_id=step_path,
                    label=display_label,
                    status="completed",
                )
                self._runtime.store.save_task(self.task)
            return result.value
        except Exception as error:
            async with self._state_lock:
                self.task.emit(
                    "task_progress",
                    progress_type="workflow_agent",
                    step_id=step_path,
                    label=display_label,
                    status="failed",
                    error=f"{type(error).__name__}: {error}",
                )
                self._runtime.store.save_task(self.task)
            raise

    async def _invoke_runner(
        self,
        prompt: str,
        *,
        schema: dict[str, Any] | None,
        label: str,
    ) -> WorkflowAgentResult:
        """原子预留调用预算，并统一统计每一次真实模型尝试。"""

        self._ensure_before_deadline()
        async with self._semaphore:
            async with self._state_lock:
                if self.task.agent_calls >= self._runtime.limits.max_agent_calls:
                    raise WorkflowInputError("Workflow Agent 调用次数已经耗尽")
                self.task.agent_calls += 1
                self._runtime.store.save_task(self.task)

            result = await asyncio.to_thread(
                self._runtime.runner.run,
                prompt,
                schema=schema,
                label=label,
            )
            if not isinstance(result, WorkflowAgentResult):
                raise TypeError("WorkflowAgentRunner.run() 必须返回 WorkflowAgentResult")
            if min(result.input_tokens, result.output_tokens) < 0:
                raise WorkflowInputError("模型 Token 统计不能为负数")

            async with self._state_lock:
                self.task.input_tokens += result.input_tokens
                self.task.output_tokens += result.output_tokens
                self._runtime.store.save_task(self.task)
                if self.task.total_tokens > self._runtime.limits.max_total_tokens:
                    raise WorkflowInputError(
                        "Workflow Token 预算已经耗尽："
                        f"{self.task.total_tokens} > "
                        f"{self._runtime.limits.max_total_tokens}"
                    )
            self._ensure_before_deadline()
            return result

    def _ensure_before_deadline(self) -> None:
        if monotonic() >= self._deadline:
            raise TimeoutError("Workflow 已超过总执行时限")

    async def parallel(
        self,
        thunks: Sequence[Callable[[], Awaitable[T]]],
    ) -> list[T]:
        """并发启动全部任务，并在 Barrier 处等待全部结果。"""

        if not thunks:
            return []
        if any(not callable(thunk) for thunk in thunks):
            raise WorkflowInputError("parallel 的每一项都必须是异步工厂")
        return list(await asyncio.gather(*(thunk() for thunk in thunks)))

    async def pipeline(
        self,
        items: Sequence[Any],
        *stages: Callable[[Any, Any, int], Awaitable[Any]],
    ) -> list[Any]:
        """每个 item 独立穿过全部 Stage，不设置阶段间全局 Barrier。"""

        if not stages:
            raise WorkflowInputError("pipeline 至少需要一个 Stage")

        async def run_item(item: Any, index: int) -> Any:
            value = item
            for stage in stages:
                value = await stage(value, item, index)
            return value

        return list(
            await asyncio.gather(*(run_item(item, index) for index, item in enumerate(items)))
        )

    async def workflow(self, name: str, args: dict[str, Any] | None = None) -> Any:
        """运行一层嵌套可信工作流，并共享预算、锁和 Journal。"""

        if self.depth >= self._runtime.limits.max_nested_depth:
            raise WorkflowInputError(
                f"Workflow 最多允许 {self._runtime.limits.max_nested_depth} 层嵌套"
            )
        definition = self._runtime.registry.get(name)
        normalized_args = self._runtime.validate_args(definition, args)
        nested_context = WorkflowExecutionContext(
            runtime=self._runtime,
            task=self.task,
            journal=self.journal,
            definition=definition,
            semaphore=self._semaphore,
            state_lock=self._state_lock,
            seen_step_paths=self._seen_step_paths,
            deadline=self._deadline,
            workflow_path=(
                f"{self.workflow_path}/workflow:{definition.metadata.name}"
                f"@{definition.metadata.version}"
            ),
            depth=self.depth + 1,
        )
        result = await definition.script(nested_context, normalized_args)
        output_error = (
            validate_json_value(result, definition.metadata.output_schema)
            if definition.metadata.output_schema is not None
            else None
        )
        if output_error:
            raise WorkflowInputError(f"嵌套 Workflow {name!r} 输出不符合 Schema：{output_error}")
        return result


class WorkflowRuntime:
    """执行、持久化并恢复宿主注册的可信 Workflow。"""

    def __init__(
        self,
        *,
        registry: WorkflowRegistry,
        runner: WorkflowAgentRunner,
        store: WorkflowStore,
        limits: WorkflowLimits | None = None,
    ) -> None:
        self.registry = registry
        self.runner = runner
        self.store = store
        self.limits = limits or WorkflowLimits()

    async def run(
        self,
        name: str,
        *,
        args: dict[str, Any] | None = None,
        resume_from_run_id: str | None = None,
    ) -> WorkflowRunResult:
        definition = self.registry.get(name)
        normalized_args = self.validate_args(definition, args)
        resumed = resume_from_run_id is not None

        if resumed:
            run_id = self.store.validate_run_id(resume_from_run_id)
        else:
            run_id = self.store.new_run_id()

        # 恢复校验也必须位于同一把 Run 锁内，否则两个恢复者都可能
        # 在读取旧快照后同时进入执行。
        lock = self.store.acquire(run_id)
        try:
            if resumed:
                task = self.store.load_task(run_id)
                self._validate_resume(
                    task=task,
                    definition=definition,
                    args=normalized_args,
                )
                if task.status is WorkflowStatus.COMPLETED:
                    return WorkflowRunResult(
                        task=task,
                        result=self.store.load_output(run_id),
                        resumed=True,
                        reused_completed_run=True,
                    )
            else:
                task = WorkflowTask(
                    run_id=run_id,
                    workflow_name=name,
                    workflow_version=definition.metadata.version,
                    definition_fingerprint=definition.fingerprint,
                    args=normalized_args,
                )

            journal = WorkflowJournal(self.store.journal_path(run_id))
            task.status = WorkflowStatus.RUNNING
            task.error = None
            task.emit(
                "task_started",
                run_id=run_id,
                workflow_name=name,
                resumed=resumed,
            )
            self.store.save_task(task)

            context = WorkflowExecutionContext(
                runtime=self,
                task=task,
                journal=journal,
                definition=definition,
                semaphore=asyncio.Semaphore(self.limits.max_concurrency),
                state_lock=asyncio.Lock(),
                seen_step_paths=set(),
                deadline=monotonic() + self.limits.timeout_seconds,
                workflow_path=f"workflow:{name}@{definition.metadata.version}",
            )
            try:
                async with asyncio.timeout(self.limits.timeout_seconds):
                    result = await definition.script(context, normalized_args)
                # 最终输出必须满足可信定义并能安全持久化。
                output_error = (
                    validate_json_value(result, definition.metadata.output_schema)
                    if definition.metadata.output_schema is not None
                    else None
                )
                if output_error:
                    raise WorkflowInputError(f"Workflow 输出不符合 Schema：{output_error}")
                json.dumps(result, ensure_ascii=False)
                task.status = WorkflowStatus.COMPLETED
                task.emit(
                    "task_notification",
                    status="completed",
                    run_id=run_id,
                )
                self.store.save_output(run_id, result)
                self.store.save_task(task)
                return WorkflowRunResult(task=task, result=result, resumed=resumed)
            except Exception as error:  # noqa: BLE001 - 失败必须落盘后回到工具边界
                task.status = WorkflowStatus.FAILED
                task.error = f"{type(error).__name__}: {error}"
                task.emit(
                    "task_notification",
                    status="failed",
                    run_id=run_id,
                    error=task.error,
                )
                self.store.save_output(run_id, {"error": task.error})
                self.store.save_task(task)
                return WorkflowRunResult(task=task, result=None, resumed=resumed)
        finally:
            lock.release()

    def validate_args(
        self,
        definition: WorkflowDefinition,
        args: dict[str, Any] | None,
    ) -> dict[str, Any]:
        normalized = {} if args is None else args
        if not isinstance(normalized, dict):
            raise WorkflowInputError("Workflow args 必须是对象")
        try:
            # Round-trip 阻止 Path、自定义对象等隐式进入持久化协议。
            result = json.loads(json.dumps(normalized, ensure_ascii=False))
        except (TypeError, ValueError) as error:
            raise WorkflowInputError(f"Workflow args 必须可 JSON 序列化：{error}") from error
        schema_error = validate_json_value(result, definition.metadata.input_schema)
        if schema_error:
            raise WorkflowInputError(f"Workflow args 不符合 Schema：{schema_error}")
        return result

    @staticmethod
    def _validate_resume(
        *,
        task: WorkflowTask,
        definition: WorkflowDefinition,
        args: dict[str, Any],
    ) -> None:
        if task.workflow_name != definition.metadata.name or task.args != args:
            raise WorkflowConflictError("恢复 Workflow 时 name 或 args 与原 Run 不一致")
        if task.workflow_version != definition.metadata.version:
            raise WorkflowConflictError("Workflow 版本已经变化，不能复用旧 Run")
        if task.definition_fingerprint != definition.fingerprint:
            raise WorkflowConflictError("Workflow 定义已经变化，不能复用旧 Journal")
