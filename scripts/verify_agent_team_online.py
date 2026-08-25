"""S13 真实模型 Agent Team 在线冒烟验证。"""

from __future__ import annotations

import sys
import tempfile
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from coding_agent.teams.coordinator import TeamCoordinator
from coding_agent.teams.models import TeamMessageKind
from coding_agent.workspace_tools import PROJECT_ROOT as REPOSITORY_ROOT
from coding_agent.workspace_tools import WORKSPACE_ROOT


def wait_for_lead_events(
    coordinator: TeamCoordinator,
    *,
    timeout_seconds: float,
    expected_kinds: frozenset[TeamMessageKind],
) -> tuple[object, ...]:
    deadline = time.monotonic() + timeout_seconds
    collected: list[object] = []
    while time.monotonic() < deadline:
        remaining = max(0.0, deadline - time.monotonic())
        if coordinator.wait_for_lead_events(timeout_seconds=min(1.0, remaining)):
            collected.extend(coordinator.consume_lead_events())
            observed_kinds = {event.kind for event in collected}
            if TeamMessageKind.FAILURE in observed_kinds:
                failure = next(
                    event
                    for event in collected
                    if event.kind is TeamMessageKind.FAILURE
                )
                raise RuntimeError(f"Teammate 在线执行失败：{failure.content}")
            if expected_kinds <= observed_kinds:
                return tuple(collected)
    raise RuntimeError("等待 Lead 团队事件超时")


def main() -> None:
    """验证真实 Teammate 的任务执行、独立结果事件和关机握手。"""

    with tempfile.TemporaryDirectory(prefix="coding-agent-s13-") as temp_dir:
        state_root = Path(temp_dir)
        coordinator = TeamCoordinator(
            task_root=state_root / "tasks",
            mailbox_root=state_root / "mailboxes",
            worktrees_root=state_root / "worktrees",
            repository_root=REPOSITORY_ROOT,
            default_workspace=WORKSPACE_ROOT,
        )
        try:
            task = coordinator.task_service.create(
                subject="在线读取 hello 函数",
                description=(
                    "读取 hello.py，准确说明 hello() 的返回值。"
                    "不要修改任何文件，只依据真实读取内容回答。"
                ),
            )
            coordinator.spawn_teammate(
                name="reader",
                role="只读代码核验",
                prompt="使用只读工具核验任务，不得修改文件。",
                task_id=task.task_id,
                require_plan=False,
            )

            result_events = wait_for_lead_events(
                coordinator,
                timeout_seconds=60.0,
                expected_kinds=frozenset(
                    {TeamMessageKind.RESULT, TeamMessageKind.IDLE_NOTIFICATION}
                ),
            )
            kinds = [event.kind for event in result_events]
            if TeamMessageKind.RESULT not in kinds:
                raise RuntimeError("在线验证没有收到 RESULT")
            if TeamMessageKind.IDLE_NOTIFICATION not in kinds:
                raise RuntimeError("在线验证没有收到独立 IDLE_NOTIFICATION")

            result = next(
                event
                for event in result_events
                if event.kind is TeamMessageKind.RESULT
            )
            completed = coordinator.task_service.get(task.task_id)
            print("\n===== S13 Online Team Result =====")
            print(f"task_id: {task.task_id}")
            print(f"task_status: {completed.status.value}")
            print(f"teammate_result: {result.content}")

            shutdown = coordinator.protocol_manager.request_shutdown(
                "reader",
                reason="在线验收已经完成",
            )
            shutdown_events = wait_for_lead_events(
                coordinator,
                timeout_seconds=10.0,
                expected_kinds=frozenset({TeamMessageKind.SHUTDOWN_RESPONSE}),
            )
            response = next(
                event
                for event in shutdown_events
                if event.kind is TeamMessageKind.SHUTDOWN_RESPONSE
            )
            if response.request_id != shutdown.request_id:
                raise RuntimeError("关机响应 request_id 不匹配")

            print(f"shutdown_request_id: {shutdown.request_id}")
            print("[PASS] 真实模型 S13 Agent Team 在线验证通过")
        finally:
            coordinator.stop_all()


if __name__ == "__main__":
    main()
