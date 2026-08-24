"""LocalCommandRunner 真实受限子进程测试。"""

from __future__ import annotations

from pathlib import Path

import pytest

from coding_agent import command_tools, workspace_tools
from coding_agent.background import (
    BackgroundJobStatus,
    BackgroundManager,
    BackgroundRunResult,
    LocalCommandRunner,
)
from coding_agent.command_tools import MAX_COMMAND_OUTPUT_BYTES


@pytest.fixture
def isolated_workspace(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> Path:
    """把命令执行边界临时切换到 pytest 的隔离目录。"""

    monkeypatch.setattr(
        command_tools,
        "WORKSPACE_ROOT",
        tmp_path,
    )
    monkeypatch.setattr(
        workspace_tools,
        "WORKSPACE_ROOT",
        tmp_path,
    )
    return tmp_path


def write_script(
    workspace: Path,
    name: str,
    source: str,
) -> None:
    """向隔离工作区写入一个测试脚本。"""

    (workspace / name).write_text(
        source,
        encoding="utf-8",
    )


def test_local_runner_executes_python_successfully(
    isolated_workspace: Path,
) -> None:
    """合法 Python 文件应映射为成功结果。"""

    write_script(
        isolated_workspace,
        "success.py",
        'print("后台执行成功")\n',
    )

    result = LocalCommandRunner().run(
        program="python",
        arguments=("success.py",),
        timeout_seconds=5,
    )

    assert isinstance(result, BackgroundRunResult)
    assert result.exit_code == 0
    assert result.output == "后台执行成功"
    assert result.error is None
    assert result.timed_out is False


def test_local_runner_preserves_nonzero_exit_code(
    isolated_workspace: Path,
) -> None:
    """程序自身失败应保留真实非零退出码。"""

    write_script(
        isolated_workspace,
        "failure.py",
        (
            "import sys\n"
            'print("执行失败")\n'
            "sys.exit(7)\n"
        ),
    )

    result = LocalCommandRunner().run(
        program="python",
        arguments=("failure.py",),
        timeout_seconds=5,
    )

    assert result.exit_code == 7
    assert result.output == "执行失败"
    assert result.error is None
    assert result.timed_out is False


def test_local_runner_maps_timeout(
    isolated_workspace: Path,
) -> None:
    """超过时限的进程应被杀死并映射成超时结果。"""

    write_script(
        isolated_workspace,
        "slow.py",
        (
            "import time\n"
            'print("开始等待", flush=True)\n'
            "time.sleep(5)\n"
        ),
    )

    result = LocalCommandRunner().run(
        program="python",
        arguments=("slow.py",),
        timeout_seconds=1,
    )

    assert result.exit_code is None
    assert "开始等待" in result.output
    assert result.error == "后台命令执行超过 1 秒"
    assert result.timed_out is True


def test_local_runner_marks_truncated_output(
    isolated_workspace: Path,
) -> None:
    """超大输出必须截断，并把不完整事实告诉 Agent。"""

    write_script(
        isolated_workspace,
        "large_output.py",
        (
            f'print("x" * {MAX_COMMAND_OUTPUT_BYTES + 1024})\n'
        ),
    )

    result = LocalCommandRunner().run(
        program="python",
        arguments=("large_output.py",),
        timeout_seconds=5,
    )

    assert result.exit_code == 0
    assert "Harness 提示" in result.output
    assert "当前只保留了前半部分" in result.output
    assert len(result.output) < MAX_COMMAND_OUTPUT_BYTES + 1024


def test_local_runner_does_not_forward_api_key(
    isolated_workspace: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """宿主进程中的敏感 API Key 不得自动进入子进程。"""

    monkeypatch.setenv(
        "LLM_API_KEY",
        "should-not-reach-child",
    )
    write_script(
        isolated_workspace,
        "read_secret.py",
        (
            "import os\n"
            'print(os.getenv("LLM_API_KEY", "missing"))\n'
        ),
    )

    result = LocalCommandRunner().run(
        program="python",
        arguments=("read_secret.py",),
        timeout_seconds=5,
    )

    assert result.exit_code == 0
    assert result.output == "missing"


@pytest.mark.parametrize(
    ("program", "arguments"),
    [
        ("powershell", ("-Command", "Get-ChildItem")),
        ("python", ("-c", "print('unsafe')")),
        ("ruff", ("check", "--fix", ".")),
    ],
    ids=["program-not-allowed", "python-c-denied", "ruff-fix-denied"],
)
def test_local_runner_reuses_existing_command_guards(
    isolated_workspace: Path,
    program: str,
    arguments: tuple[str, ...],
) -> None:
    """后台 Runner 不得绕过同步命令工具的安全规则。"""

    del isolated_workspace

    with pytest.raises(ValueError):
        LocalCommandRunner().run(
            program=program,
            arguments=arguments,
            timeout_seconds=5,
        )


def test_manager_and_local_runner_complete_real_process(
    isolated_workspace: Path,
) -> None:
    """Manager、线程、Runner 和真实子进程应完整贯通。"""

    write_script(
        isolated_workspace,
        "manager_success.py",
        'print("完整后台链路成功")\n',
    )
    manager = BackgroundManager(
        runner=LocalCommandRunner(),
        job_id_factory=lambda: "bg_abcdef12",
    )

    submitted = manager.submit(
        source_tool_call_id="call_real_process",
        agent_name="main-agent",
        program="python",
        arguments=("manager_success.py",),
        timeout_seconds=5,
    )
    finished = manager.wait_for_job(
        submitted.job_id,
        timeout_seconds=10,
    )

    assert finished is not None
    assert finished.status == BackgroundJobStatus.COMPLETED
    assert finished.output == "完整后台链路成功"
    assert manager.drain_notifications() == (finished,)
