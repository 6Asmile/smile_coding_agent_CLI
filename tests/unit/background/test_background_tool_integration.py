"""run_command 工具与 BackgroundManager 集成测试。"""

from __future__ import annotations

from pathlib import Path
from threading import Event

import pytest

from coding_agent import command_tools, workspace_tools
from coding_agent.background import (
    BackgroundJobStatus,
    BackgroundManager,
    BackgroundRunResult,
)
from coding_agent.command_tools import CommandExecutionResult
from coding_agent.tool_executor import execute_tool_with_hooks


class ControlledRunner:
    """由测试控制完成时机的后台 Runner。"""

    def __init__(self) -> None:
        self.started = Event()
        self.release = Event()

    def run(
        self,
        *,
        program: str,
        arguments: tuple[str, ...],
        timeout_seconds: int,
    ) -> BackgroundRunResult:
        del program, arguments, timeout_seconds
        self.started.set()

        if not self.release.wait(timeout=2):
            raise TimeoutError("测试没有释放后台 Runner")

        return BackgroundRunResult.completed(output="后台完成")


@pytest.fixture
def isolated_workspace(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> Path:
    """把命令路径校验切换到隔离目录。"""

    monkeypatch.setattr(command_tools, "WORKSPACE_ROOT", tmp_path)
    monkeypatch.setattr(workspace_tools, "WORKSPACE_ROOT", tmp_path)
    return tmp_path


def approve(
    tool_name: str,
    tool_input: dict[str, object],
    reason: str,
) -> bool:
    """测试审批回调：允许执行。"""

    assert tool_name == "run_command"
    assert reason.strip()
    assert "program" in tool_input
    return True


def reject(
    tool_name: str,
    tool_input: dict[str, object],
    reason: str,
) -> bool:
    """测试审批回调：拒绝执行。"""

    del tool_name, tool_input, reason
    return False


def test_default_path_keeps_synchronous_behavior(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """不提供 run_in_background 时必须继续同步执行。"""

    calls: list[tuple[str, list[str], int]] = []

    def fake_run_command(
        program: str,
        arguments: list[str] | tuple[str, ...] | None,
        timeout_seconds: int,
    ) -> CommandExecutionResult:
        calls.append((program, list(arguments or ()), timeout_seconds))
        return CommandExecutionResult(
            program="python",
            arguments=("hello.py",),
            exit_code=0,
            output="同步完成",
            timed_out=False,
            output_truncated=False,
        )

    monkeypatch.setattr(
        "coding_agent.tool_executor.run_command",
        fake_run_command,
    )

    result, is_error = execute_tool_with_hooks(
        tool_call_id="call_sync",
        tool_name="run_command",
        tool_input={
            "program": "python",
            "arguments": ["hello.py"],
        },
        agent_round=1,
        approval_callback=approve,
    )

    assert is_error is False
    assert "同步完成" in result
    assert calls == [("python", ["hello.py"], 20)]


def test_background_path_returns_job_id_without_waiting(
    isolated_workspace: Path,
) -> None:
    """后台路径应立即返回 ID，并保留真实 tool_call_id。"""

    (isolated_workspace / "slow.py").write_text(
        'print("slow")\n',
        encoding="utf-8",
    )
    runner = ControlledRunner()
    manager = BackgroundManager(
        runner=runner,
        job_id_factory=lambda: "bg_a1b2c3d4",
    )

    result, is_error = execute_tool_with_hooks(
        tool_call_id="call_background_123",
        tool_name="run_command",
        tool_input={
            "program": "python",
            "arguments": ["slow.py"],
            "timeout_seconds": 5,
            "run_in_background": True,
        },
        agent_round=1,
        approval_callback=approve,
        background_manager=manager,
        agent_name="main-agent",
    )

    try:
        assert is_error is False
        assert "bg_a1b2c3d4" in result
        assert "状态：running" in result
        assert runner.started.wait(timeout=1)

        jobs = manager.list_jobs()
        assert len(jobs) == 1
        assert jobs[0].status == BackgroundJobStatus.RUNNING
        assert jobs[0].source_tool_call_id == "call_background_123"
        assert jobs[0].agent_name == "main-agent"
    finally:
        runner.release.set()

    finished = manager.wait_for_job("bg_a1b2c3d4", timeout_seconds=1)
    assert finished is not None
    assert finished.status == BackgroundJobStatus.COMPLETED


def test_invalid_background_command_does_not_create_job(
    isolated_workspace: Path,
) -> None:
    """预检失败时必须在注册 Job 之前结束。"""

    del isolated_workspace
    manager = BackgroundManager(
        runner=ControlledRunner(),
    )

    result, is_error = execute_tool_with_hooks(
        tool_call_id="call_invalid",
        tool_name="run_command",
        tool_input={
            "program": "python",
            "arguments": ["-c", "print('unsafe')"],
            "run_in_background": True,
        },
        agent_round=1,
        approval_callback=approve,
        background_manager=manager,
    )

    assert is_error is True
    assert "不能使用 -c、-m" in result
    assert manager.list_jobs() == ()


def test_missing_manager_returns_explicit_error(
    isolated_workspace: Path,
) -> None:
    """后台模式缺少 Manager 时不能退化为同步执行。"""

    (isolated_workspace / "hello.py").write_text(
        'print("hello")\n',
        encoding="utf-8",
    )

    result, is_error = execute_tool_with_hooks(
        tool_call_id="call_no_manager",
        tool_name="run_command",
        tool_input={
            "program": "python",
            "arguments": ["hello.py"],
            "run_in_background": True,
        },
        agent_round=1,
        approval_callback=approve,
    )

    assert is_error is True
    assert result == "BackgroundManager 尚未初始化"


def test_rejected_approval_never_creates_background_job(
    isolated_workspace: Path,
) -> None:
    """后台模式不能绕过 run_command 的人工审批。"""

    (isolated_workspace / "hello.py").write_text(
        'print("hello")\n',
        encoding="utf-8",
    )
    manager = BackgroundManager(
        runner=ControlledRunner(),
    )

    result, is_error = execute_tool_with_hooks(
        tool_call_id="call_rejected",
        tool_name="run_command",
        tool_input={
            "program": "python",
            "arguments": ["hello.py"],
            "run_in_background": True,
        },
        agent_round=1,
        approval_callback=reject,
        background_manager=manager,
    )

    assert is_error is True
    assert result == "用户拒绝执行工具：run_command"
    assert manager.list_jobs() == ()


def test_non_boolean_background_flag_is_rejected(
    isolated_workspace: Path,
) -> None:
    """绕过模型 Schema 的内部调用仍必须接受运行时校验。"""

    (isolated_workspace / "hello.py").write_text(
        'print("hello")\n',
        encoding="utf-8",
    )
    manager = BackgroundManager(
        runner=ControlledRunner(),
    )

    result, is_error = execute_tool_with_hooks(
        tool_call_id="call_bad_flag",
        tool_name="run_command",
        tool_input={
            "program": "python",
            "arguments": ["hello.py"],
            "run_in_background": "true",
        },
        agent_round=1,
        approval_callback=approve,
        background_manager=manager,
    )

    assert is_error is True
    # 当前 Host 会在 Permission/Handler 之前统一校验 Schema，
    # 因此畸形输入不会再进入命令工具实现。
    assert result == "工具参数校验失败：run_command.run_in_background 必须是布尔值"
    assert manager.list_jobs() == ()
