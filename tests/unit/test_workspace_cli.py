"""工作区切换的 CLI 生命周期与隔离边界测试。"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pytest

from coding_agent import agent_loop
from coding_agent.harness.session import AgentSession, SessionManager
from coding_agent.session_store import InMemorySessionRepository
from coding_agent.workspace_state import workspace_state_paths
from coding_agent.workspace_tools import (
    get_workspace_root,
    set_workspace_root,
    validate_explicit_workspace_root,
)


class FakeGoalController:
    """测试 Session 元数据时所需的最小 Goal 替身。"""

    active_goal = None


@dataclass
class FakeScheduler:
    jobs: tuple[object, ...] = ()
    pending_delivery_count: int = 0
    tracked_delivery_count: int = 0

    def list_jobs(self) -> list[object]:
        return list(self.jobs)


@dataclass
class FakeCronAdapter:
    scheduler: FakeScheduler


class FakeCronRuntime:
    def __init__(self) -> None:
        self.started = False
        self.stopped = False

    def start(self) -> None:
        self.started = True

    def stop(self) -> None:
        self.stopped = True


class FakeTeamCoordinator:
    def __init__(self, *, pending: bool = False) -> None:
        self.pending = pending
        self.stopped = False

    def has_pending_work(self) -> bool:
        return self.pending

    def stop_all(self) -> None:
        self.stopped = True


def _session_manager(root: Path) -> SessionManager:
    return SessionManager(
        session_factory=lambda: AgentSession(goal_controller=FakeGoalController()),
        workspace_root=root,
    )


def _runtime(root: Path, *, jobs: tuple[object, ...] = ()) -> agent_loop.CliWorkspaceRuntime:
    return agent_loop.CliWorkspaceRuntime(
        state_paths=workspace_state_paths(root),
        cron_tool_adapter=FakeCronAdapter(FakeScheduler(jobs=jobs)),  # type: ignore[arg-type]
        team_coordinator=FakeTeamCoordinator(),  # type: ignore[arg-type]
        cron_runtime=FakeCronRuntime(),  # type: ignore[arg-type]
        session_manager=_session_manager(root),
    )


def test_session_repository_names_are_isolated_by_workspace_namespace(tmp_path: Path) -> None:
    """两个项目都使用 default 时，也绝不能恢复对方的短期消息。"""

    repository = InMemorySessionRepository()
    first_root = tmp_path / "first"
    second_root = tmp_path / "second"
    first_root.mkdir()
    second_root.mkdir()

    first_paths = workspace_state_paths(first_root)
    second_paths = workspace_state_paths(second_root)
    first = SessionManager(
        session_factory=lambda: AgentSession(goal_controller=FakeGoalController()),
        repository=repository,
        workspace_root=first_root,
        repository_namespace=first_paths.session_namespace,
    )
    first.active.commit([{"role": "user", "content": "第一个项目的上下文"}])

    second = SessionManager(
        session_factory=lambda: AgentSession(goal_controller=FakeGoalController()),
        repository=repository,
        workspace_root=second_root,
        repository_namespace=second_paths.session_namespace,
    )
    assert second.active.messages == []
    assert second.active.workspace_root == second_root.resolve()

    restored = SessionManager(
        session_factory=lambda: AgentSession(goal_controller=FakeGoalController()),
        repository=repository,
        workspace_root=first_root,
        repository_namespace=first_paths.session_namespace,
    )
    assert restored.active.messages == [{"role": "user", "content": "第一个项目的上下文"}]
    assert restored.active.workspace_root == first_root.resolve()


def test_workspace_and_session_status_explain_same_storage_identity(tmp_path: Path) -> None:
    """CLI 状态不能把命名空间误显示成另一个 Session 名称。"""

    root = tmp_path / "external-project"
    root.mkdir()
    paths = workspace_state_paths(root)
    manager = SessionManager(
        session_factory=lambda: AgentSession(goal_controller=FakeGoalController()),
        workspace_root=root,
        repository_namespace=paths.session_namespace,
    )

    detail = manager.describe()[0]
    assert detail["name"] == "default"
    assert detail["storage_name"] == f"{paths.session_namespace}--default"
    assert detail["repository_namespace"] == paths.session_namespace


def test_workspace_switch_rebuilds_runtime_and_starts_a_new_project_session(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """切换必须回收旧线程、绑定新根目录，并绝不复用旧 Session。"""

    old_root = tmp_path / "old-project"
    new_root = tmp_path / "new-project"
    nested_source = new_root / "src" / "feature"
    (old_root / ".git").mkdir(parents=True)
    (new_root / ".git").mkdir(parents=True)
    nested_source.mkdir(parents=True)

    original_root = get_workspace_root()
    old_runtime = _runtime(old_root)
    # 显式 use 必须使用用户给出的 nested_source 本身，不能向上扩大到 new_root。
    next_runtime = _runtime(nested_source)
    created_roots: list[Path] = []

    def create_runtime(root: Path | str) -> agent_loop.CliWorkspaceRuntime:
        created_roots.append(Path(root).resolve())
        return next_runtime

    monkeypatch.setattr(agent_loop, "create_cli_workspace_runtime", create_runtime)

    try:
        switched, message = agent_loop.switch_cli_workspace(
            old_runtime,
            requested_path=nested_source,
        )
        assert switched is next_runtime
        assert "工作区切换成功" in message
        assert old_runtime.cron_runtime.stopped is True
        assert old_runtime.team_coordinator.stopped is True
        assert next_runtime.cron_runtime.started is True
        assert created_roots == [nested_source.resolve()]
        assert get_workspace_root() == nested_source.resolve()
        assert next_runtime.session_manager.active.workspace_root == nested_source.resolve()
        assert next_runtime.session_manager.active is not old_runtime.session_manager.active
    finally:
        set_workspace_root(original_root)


def test_workspace_switch_is_refused_when_cron_jobs_exist(tmp_path: Path) -> None:
    """尚未绑定项目身份的活动 Cron Job 不能在切换时悄悄停摆。"""

    old_root = tmp_path / "old-project"
    new_root = tmp_path / "new-project"
    (old_root / ".git").mkdir(parents=True)
    (new_root / ".git").mkdir(parents=True)
    runtime = _runtime(old_root, jobs=(object(),))

    with pytest.raises(RuntimeError, match="Cron Job"):
        agent_loop.switch_cli_workspace(runtime, requested_path=new_root)

    assert runtime.cron_runtime.stopped is False
    assert runtime.team_coordinator.stopped is False


def test_workspace_command_accepts_quoted_relative_path(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Windows 含空格项目路径可通过 `/workspace use "..."` 正确解析。"""

    old_root = tmp_path / "old project"
    new_root = old_root / "nested project"
    (old_root / ".git").mkdir(parents=True)
    (new_root / ".git").mkdir(parents=True)
    runtime = _runtime(old_root)
    next_runtime = _runtime(new_root)

    monkeypatch.setattr(agent_loop, "switch_cli_workspace", lambda _runtime, *, requested_path: (next_runtime, str(requested_path)))
    switched, output = agent_loop.handle_workspace_command(
        '/workspace use "nested project"',
        runtime=runtime,
    )

    assert switched is next_runtime
    assert Path(output).resolve() == new_root.resolve()


def test_explicit_workspace_root_does_not_search_parent_project(
    tmp_path: Path,
) -> None:
    """显式工作区即使位于 Git 仓库内，也必须精确保持用户给出的目录。"""

    repository_root = tmp_path / "repository"
    explicit_root = repository_root / "scratch" / "notes"
    (repository_root / ".git").mkdir(parents=True)
    explicit_root.mkdir(parents=True)

    assert validate_explicit_workspace_root(explicit_root) == explicit_root.resolve()


def test_explicit_workspace_root_requires_write_permission(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """权限探测失败时不能创建 Runtime 或改变当前工作区。"""

    target = tmp_path / "read-only"
    target.mkdir()

    def deny_probe(*_args: object, **_kwargs: object) -> tuple[int, str]:
        raise PermissionError("denied")

    monkeypatch.setattr("coding_agent.workspace_tools.tempfile.mkstemp", deny_probe)

    with pytest.raises(PermissionError, match="创建 Workspace 失败：没有目录写入权限"):
        validate_explicit_workspace_root(target)


def test_missing_explicit_workspace_is_reported_as_creation_failure(
    tmp_path: Path,
) -> None:
    """显式路径不存在时不能退回父项目或自动创建未知目录。"""

    missing = tmp_path / "missing"

    with pytest.raises(FileNotFoundError, match="创建 Workspace 失败：目录不存在"):
        validate_explicit_workspace_root(missing)


def test_non_git_directory_creates_workspace_with_team_disabled(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Team/Worktree 依赖 Git，但单 Agent 文件工作区不应被一起拒绝。"""

    target = tmp_path / "plain-workspace"
    target.mkdir()
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "local-app-data"))
    monkeypatch.setattr(
        agent_loop,
        "create_default_session_repository",
        InMemorySessionRepository,
    )

    runtime = agent_loop.create_cli_workspace_runtime(target)

    assert runtime.state_paths.workspace_root == target.resolve()
    assert runtime.session_manager.active.workspace_root == target.resolve()
    assert runtime.team_coordinator is None
    assert runtime.team_unavailable_reason
    assert "Team/Worktree：不可用" in agent_loop.render_workspace_status(runtime)
