"""Agent Team 的类型化计划审批与关机握手协议。"""

from __future__ import annotations

import json
import secrets
from dataclasses import dataclass, replace
from enum import StrEnum
from threading import RLock

from coding_agent.hooks import HookResult, ToolCallContext
from coding_agent.teams.errors import TeamProtocolError
from coding_agent.teams.file_mailbox import FileMessageBus
from coding_agent.teams.models import (
    TeamMessageKind,
    validate_agent_name,
    validate_message_content,
    validate_request_id,
)
from coding_agent.teams.registry import TeammateStatus, TeamRegistry


class TeamProtocolKind(StrEnum):
    """当前受 Harness 管理的控制协议。"""

    PLAN = "plan"
    SHUTDOWN = "shutdown"


class TeamProtocolStatus(StrEnum):
    """一次请求的确定状态。"""

    PENDING = "pending"
    APPROVED = "approved"
    REJECTED = "rejected"


class PlanGateStatus(StrEnum):
    """Teammate 当前工作版本对应的写操作门禁。"""

    NOT_REQUIRED = "not_required"
    REQUIRED = "required"
    WAITING_APPROVAL = "waiting_approval"
    APPROVED = "approved"
    REJECTED = "rejected"


@dataclass(frozen=True, slots=True)
class TeamProtocolRecord:
    """一条由 request_id 关联请求与响应的协议记录。"""

    request_id: str
    kind: TeamProtocolKind
    requester: str
    target: str
    status: TeamProtocolStatus
    task_id: str | None
    work_version: int
    content: str


@dataclass(frozen=True, slots=True)
class PlanGateRecord:
    """一个 Teammate 在当前任务版本上的计划门禁快照。"""

    teammate: str
    required: bool
    task_id: str | None = None
    work_version: int = 0
    status: PlanGateStatus = PlanGateStatus.NOT_REQUIRED
    request_id: str | None = None


MUTATING_TEAMMATE_TOOLS = frozenset(
    {
        "write_file",
        "edit_file",
        "run_command",
        "complete_task",
    }
)


class TeamProtocolManager:
    """保存计划门禁和请求状态，并通过 MessageBus 投递控制消息。"""

    def __init__(
        self,
        *,
        message_bus: FileMessageBus,
        registry: TeamRegistry,
        lead_name: str = "lead",
    ) -> None:
        self._message_bus = message_bus
        self._registry = registry
        self._lead_name = validate_agent_name(lead_name, field_name="Lead 名称")
        self._lock = RLock()
        self._records: dict[str, TeamProtocolRecord] = {}
        self._plan_gates: dict[str, PlanGateRecord] = {}

    @staticmethod
    def _new_request_id() -> str:
        return f"req_{secrets.token_hex(8)}"

    def register_teammate(self, name: object, *, require_plan: bool) -> PlanGateRecord:
        """登记成员的计划策略；同名重复登记会被拒绝。"""

        normalized_name = validate_agent_name(name, field_name="Teammate 名称")
        if not isinstance(require_plan, bool):
            raise TeamProtocolError("require_plan 必须是布尔值")
        record = PlanGateRecord(
            teammate=normalized_name,
            required=require_plan,
            status=(PlanGateStatus.REQUIRED if require_plan else PlanGateStatus.NOT_REQUIRED),
        )
        with self._lock:
            if normalized_name in self._plan_gates:
                raise TeamProtocolError(f"Teammate 计划策略已经登记：{normalized_name}")
            self._plan_gates[normalized_name] = record
            return record

    def assignment_changed(self, name: object, *, task_id: str | None) -> PlanGateRecord:
        """任务变更时提升 work_version，并使旧计划立即失效。"""

        normalized_name = validate_agent_name(name, field_name="Teammate 名称")
        with self._lock:
            try:
                current = self._plan_gates[normalized_name]
            except KeyError as error:
                raise TeamProtocolError(f"Teammate 尚未登记计划策略：{normalized_name}") from error
            updated = replace(
                current,
                task_id=task_id,
                work_version=current.work_version + 1,
                status=(
                    PlanGateStatus.REQUIRED
                    if current.required
                    else PlanGateStatus.NOT_REQUIRED
                ),
                request_id=None,
            )
            self._plan_gates[normalized_name] = updated
            return updated

    def plan_gate(self, name: object) -> PlanGateRecord:
        normalized_name = validate_agent_name(name, field_name="Teammate 名称")
        with self._lock:
            try:
                return self._plan_gates[normalized_name]
            except KeyError as error:
                raise TeamProtocolError(f"Teammate 尚未登记计划策略：{normalized_name}") from error

    def request_plan(self, target: object, *, instruction: str) -> TeamProtocolRecord:
        """Lead 请求当前工作版本的计划。"""

        normalized_target = validate_agent_name(target, field_name="计划目标")
        if not self._registry.is_active(normalized_target):
            raise TeamProtocolError(f"Teammate 已停止，不能请求计划：{normalized_target}")
        normalized_instruction = validate_message_content(instruction)
        gate = self.plan_gate(normalized_target)
        if not gate.required:
            raise TeamProtocolError(f"Teammate {normalized_target} 不要求计划审批")
        if gate.status is PlanGateStatus.WAITING_APPROVAL:
            raise TeamProtocolError(f"Teammate {normalized_target} 已有计划等待审批")

        request_id = self._new_request_id()
        record = TeamProtocolRecord(
            request_id=request_id,
            kind=TeamProtocolKind.PLAN,
            requester=self._lead_name,
            target=normalized_target,
            status=TeamProtocolStatus.PENDING,
            task_id=gate.task_id,
            work_version=gate.work_version,
            content=normalized_instruction,
        )
        with self._lock:
            self._records[request_id] = record
            self._plan_gates[normalized_target] = replace(gate, request_id=request_id)

        self._message_bus.send(
            kind=TeamMessageKind.PLAN_REQUEST,
            sender=self._lead_name,
            recipient=normalized_target,
            content=json.dumps(
                {
                    "instruction": normalized_instruction,
                    "work_version": gate.work_version,
                    "task_id": gate.task_id,
                },
                ensure_ascii=False,
            ),
            request_id=request_id,
            task_id=gate.task_id,
        )
        return record

    def submit_plan(self, sender: object, *, plan: str) -> TeamProtocolRecord:
        """Teammate 提交与当前 request/work_version 绑定的计划。"""

        normalized_sender = validate_agent_name(sender, field_name="计划提交者")
        normalized_plan = validate_message_content(plan)
        gate = self.plan_gate(normalized_sender)
        if gate.request_id is None:
            raise TeamProtocolError("尚未收到 Lead 的计划请求")

        with self._lock:
            request = self._records.get(gate.request_id)
            if request is None or request.kind is not TeamProtocolKind.PLAN:
                raise TeamProtocolError("计划 request_id 不存在或类型不匹配")
            if request.status is not TeamProtocolStatus.PENDING:
                raise TeamProtocolError("计划请求已经结束，不能重复提交")
            if request.work_version != gate.work_version or request.task_id != gate.task_id:
                raise TeamProtocolError("计划请求对应的任务版本已经失效")

            self._plan_gates[normalized_sender] = replace(
                gate,
                status=PlanGateStatus.WAITING_APPROVAL,
            )

        self._registry.transition(
            name=normalized_sender,
            next_status=TeammateStatus.WAITING_APPROVAL,
        )
        self._message_bus.send(
            kind=TeamMessageKind.PLAN_SUBMISSION,
            sender=normalized_sender,
            recipient=self._lead_name,
            content=normalized_plan,
            request_id=request.request_id,
            task_id=gate.task_id,
        )
        return request

    def review_plan(
        self,
        request_id: object,
        *,
        approve: bool,
        feedback: str,
    ) -> TeamProtocolRecord:
        """Lead 批准或拒绝计划，并只解锁完全匹配的工作版本。"""

        normalized_request_id = validate_request_id(request_id)
        assert normalized_request_id is not None
        if not isinstance(approve, bool):
            raise TeamProtocolError("approve 必须是布尔值")
        normalized_feedback = validate_message_content(feedback)

        with self._lock:
            try:
                request = self._records[normalized_request_id]
            except KeyError as error:
                raise TeamProtocolError(f"协议请求不存在：{normalized_request_id}") from error
            if request.kind is not TeamProtocolKind.PLAN:
                raise TeamProtocolError("该 request_id 不是计划协议")
            if request.status is not TeamProtocolStatus.PENDING:
                raise TeamProtocolError("该计划已经完成审批")
            gate = self._plan_gates[request.target]
            if gate.request_id != request.request_id:
                raise TeamProtocolError("当前门禁已经切换到另一个计划请求")
            if gate.work_version != request.work_version or gate.task_id != request.task_id:
                raise TeamProtocolError("计划对应的任务版本已经失效")

            status = TeamProtocolStatus.APPROVED if approve else TeamProtocolStatus.REJECTED
            updated_request = replace(request, status=status, content=normalized_feedback)
            self._records[request.request_id] = updated_request
            self._plan_gates[request.target] = replace(
                gate,
                status=(PlanGateStatus.APPROVED if approve else PlanGateStatus.REJECTED),
            )

        if approve:
            self._registry.transition(name=request.target, next_status=TeammateStatus.WORKING)
        self._message_bus.send(
            kind=TeamMessageKind.PLAN_RESPONSE,
            sender=self._lead_name,
            recipient=request.target,
            content=normalized_feedback,
            request_id=request.request_id,
            task_id=request.task_id,
        )
        return updated_request

    def request_shutdown(self, target: object, *, reason: str) -> TeamProtocolRecord:
        """Lead 发起类型化平滑停止请求。"""

        normalized_target = validate_agent_name(target, field_name="停止目标")
        if not self._registry.is_active(normalized_target):
            raise TeamProtocolError(f"Teammate 已停止，不能请求关机：{normalized_target}")
        normalized_reason = validate_message_content(reason)
        request = TeamProtocolRecord(
            request_id=self._new_request_id(),
            kind=TeamProtocolKind.SHUTDOWN,
            requester=self._lead_name,
            target=normalized_target,
            status=TeamProtocolStatus.PENDING,
            task_id=None,
            work_version=0,
            content=normalized_reason,
        )
        with self._lock:
            self._records[request.request_id] = request
        self._message_bus.send(
            kind=TeamMessageKind.SHUTDOWN_REQUEST,
            sender=self._lead_name,
            recipient=normalized_target,
            content=normalized_reason,
            request_id=request.request_id,
        )
        return request

    def acknowledge_shutdown(self, sender: object, request_id: object) -> TeamProtocolRecord:
        """Teammate 确认关机请求并向 Lead 发送匹配响应。"""

        normalized_sender = validate_agent_name(sender, field_name="停止响应者")
        normalized_request_id = validate_request_id(request_id)
        assert normalized_request_id is not None
        with self._lock:
            request = self._records.get(normalized_request_id)
            if request is None or request.kind is not TeamProtocolKind.SHUTDOWN:
                raise TeamProtocolError("关机请求不存在或类型不匹配")
            if request.target != normalized_sender:
                raise TeamProtocolError("关机响应者与请求目标不一致")
            if request.status is not TeamProtocolStatus.PENDING:
                raise TeamProtocolError("关机请求已经响应")
            updated = replace(request, status=TeamProtocolStatus.APPROVED)
            self._records[request.request_id] = updated

        self._message_bus.send(
            kind=TeamMessageKind.SHUTDOWN_RESPONSE,
            sender=normalized_sender,
            recipient=self._lead_name,
            content="已完成当前原子步骤，接受平滑停止请求",
            request_id=request.request_id,
        )
        return updated

    def get(self, request_id: object) -> TeamProtocolRecord:
        normalized_request_id = validate_request_id(request_id)
        assert normalized_request_id is not None
        with self._lock:
            try:
                return self._records[normalized_request_id]
            except KeyError as error:
                raise TeamProtocolError(f"协议请求不存在：{normalized_request_id}") from error


class TeamPlanGateHook:
    """在真实 Handler 前阻止未获批准 Teammate 执行副作用工具。"""

    def __init__(self, manager: TeamProtocolManager) -> None:
        self._manager = manager

    def before_tool(self, context: ToolCallContext) -> HookResult | None:
        if context.tool_name not in MUTATING_TEAMMATE_TOOLS:
            return None
        if context.agent_name in {"main-agent", "lead"}:
            return None

        gate = self._manager.plan_gate(context.agent_name)
        if gate.status in {PlanGateStatus.NOT_REQUIRED, PlanGateStatus.APPROVED}:
            return None
        return HookResult(
            blocked=True,
            reason=(
                "当前任务版本尚未获得计划批准，禁止执行副作用工具："
                f"status={gate.status.value}, work_version={gate.work_version}"
            ),
        )
