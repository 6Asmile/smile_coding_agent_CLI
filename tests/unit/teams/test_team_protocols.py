"""S13 类型化团队协议与计划硬门禁测试。"""

from pathlib import Path

from coding_agent.hooks import ToolCallContext
from coding_agent.teams.file_mailbox import FileMessageBus
from coding_agent.teams.models import TeamMessageKind
from coding_agent.teams.protocols import (
    PlanGateStatus,
    TeamPlanGateHook,
    TeamProtocolManager,
    TeamProtocolStatus,
)
from coding_agent.teams.registry import TeammateStatus, TeamRegistry


def create_protocol_manager(tmp_path: Path) -> tuple[TeamProtocolManager, TeamRegistry, FileMessageBus]:
    registry = TeamRegistry()
    registry.register(name="coder", role="实现代码", prompt="完成任务")
    registry.transition(name="coder", next_status=TeammateStatus.WORKING)
    bus = FileMessageBus(tmp_path / "mailboxes")
    return TeamProtocolManager(message_bus=bus, registry=registry), registry, bus


def tool_context(tool_name: str) -> ToolCallContext:
    return ToolCallContext(
        tool_call_id="call_test",
        tool_name=tool_name,
        tool_input={},
        agent_round=1,
        agent_name="coder",
    )


def test_plan_gate_blocks_mutation_until_matching_plan_is_approved(tmp_path: Path) -> None:
    manager, registry, bus = create_protocol_manager(tmp_path)
    manager.register_teammate("coder", require_plan=True)
    manager.assignment_changed("coder", task_id="task_1234abcd")
    hook = TeamPlanGateHook(manager)

    assert hook.before_tool(tool_context("read_file")) is None
    assert hook.before_tool(tool_context("write_file")).blocked is True

    request = manager.request_plan("coder", instruction="先调查再提交三步计划")
    inbox = bus.read_inbox("coder")
    assert inbox[0].kind is TeamMessageKind.PLAN_REQUEST
    assert inbox[0].request_id == request.request_id

    manager.submit_plan("coder", plan="1. 读取；2. 修改；3. 测试")
    assert manager.plan_gate("coder").status is PlanGateStatus.WAITING_APPROVAL
    assert registry.get("coder").status is TeammateStatus.WAITING_APPROVAL
    assert hook.before_tool(tool_context("run_command")).blocked is True

    reviewed = manager.review_plan(
        request.request_id,
        approve=True,
        feedback="计划边界清晰，批准执行",
    )
    assert reviewed.status is TeamProtocolStatus.APPROVED
    assert manager.plan_gate("coder").status is PlanGateStatus.APPROVED
    assert registry.get("coder").status is TeammateStatus.WORKING
    assert hook.before_tool(tool_context("write_file")) is None


def test_assignment_change_invalidates_old_approved_plan(tmp_path: Path) -> None:
    manager, _registry, bus = create_protocol_manager(tmp_path)
    manager.register_teammate("coder", require_plan=True)
    manager.assignment_changed("coder", task_id="task_1234abcd")
    request = manager.request_plan("coder", instruction="提交计划")
    bus.read_inbox("coder")
    manager.submit_plan("coder", plan="执行并验证")
    bus.read_inbox("lead")
    manager.review_plan(request.request_id, approve=True, feedback="批准")
    bus.read_inbox("coder")

    next_gate = manager.assignment_changed("coder", task_id="task_deadbeef")

    assert next_gate.work_version == 2
    assert next_gate.status is PlanGateStatus.REQUIRED
    assert next_gate.request_id is None
    assert TeamPlanGateHook(manager).before_tool(tool_context("edit_file")).blocked is True


def test_shutdown_uses_typed_request_response_pair(tmp_path: Path) -> None:
    manager, _registry, bus = create_protocol_manager(tmp_path)
    manager.register_teammate("coder", require_plan=False)

    request = manager.request_shutdown("coder", reason="团队任务已经收口")
    delivered = bus.read_inbox("coder")
    assert delivered[0].kind is TeamMessageKind.SHUTDOWN_REQUEST
    assert delivered[0].request_id == request.request_id

    response = manager.acknowledge_shutdown("coder", request.request_id)
    lead_messages = bus.read_inbox("lead")
    assert response.status is TeamProtocolStatus.APPROVED
    assert lead_messages[0].kind is TeamMessageKind.SHUTDOWN_RESPONSE
    assert lead_messages[0].request_id == request.request_id
