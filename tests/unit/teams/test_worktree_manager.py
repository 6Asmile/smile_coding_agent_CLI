"""任务级 Git Worktree 创建、失败关闭和宿主清理测试。"""

import subprocess
from pathlib import Path

import pytest

from coding_agent.tasks.errors import TaskValidationError
from coding_agent.tasks.file_store import FileTaskStore
from coding_agent.tasks.models import TaskStatus
from coding_agent.tasks.service import TaskService
from coding_agent.teams.errors import TeamWorktreeError
from coding_agent.teams.worktrees import WorktreeManager


def git(repository: Path, *arguments: str) -> None:
    subprocess.run(
        ["git", *arguments],
        cwd=repository,
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )


def create_repository(tmp_path: Path) -> Path:
    repository = tmp_path / "repository"
    repository.mkdir()
    git(repository, "init")
    git(repository, "config", "user.email", "s13@example.invalid")
    git(repository, "config", "user.name", "S13 Test")
    (repository / "hello.py").write_text("print('hello')\n", encoding="utf-8")
    git(repository, "add", "hello.py")
    git(repository, "commit", "-m", "initial")
    return repository


def test_worktree_binding_is_validated_before_claim_and_branch_is_retained(tmp_path: Path) -> None:
    repository = create_repository(tmp_path)
    manager = WorktreeManager(
        repository_root=repository,
        worktrees_root=repository / ".worktrees",
        workspace_relative_path=Path("."),
    )
    service = TaskService(
        FileTaskStore(tmp_path / "tasks"),
        workspace_resolver=manager.resolve_task_workspace,
    )
    task = service.create(subject="隔离修改")

    bound, binding = manager.create_for_task(
        name="coder-one",
        task_id=task.task_id,
        task_service=service,
    )
    assert bound.worktree == "coder-one"
    assert binding.workspace_root.is_dir()
    claimed = service.claim(task_id=task.task_id, owner="coder")
    assert claimed.status is TaskStatus.IN_PROGRESS
    completed, _ = service.complete(task_id=task.task_id, owner="coder")
    assert completed.status is TaskStatus.COMPLETED

    cleaned = manager.remove_completed_task(task_id=task.task_id, task_service=service)
    assert cleaned.worktree is None
    assert binding.checkout_root.exists() is False
    branches = subprocess.run(
        ["git", "branch", "--list", binding.branch],
        cwd=repository,
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
    ).stdout
    assert binding.branch in branches


def test_broken_binding_fails_closed_instead_of_using_default_workspace(tmp_path: Path) -> None:
    repository = create_repository(tmp_path)
    manager = WorktreeManager(
        repository_root=repository,
        worktrees_root=repository / ".worktrees",
        workspace_relative_path=Path("."),
    )
    service = TaskService(
        FileTaskStore(tmp_path / "tasks"),
        workspace_resolver=manager.resolve_task_workspace,
    )
    task = service.create(subject="损坏绑定")
    service.bind_worktree(task_id=task.task_id, worktree="missing")

    with pytest.raises(TeamWorktreeError, match="不存在"):
        service.claim(task_id=task.task_id, owner="coder")

    unchanged = service.get(task.task_id)
    assert unchanged.status is TaskStatus.PENDING
    assert unchanged.owner is None


def test_bound_task_without_resolver_is_rejected(tmp_path: Path) -> None:
    service = TaskService(FileTaskStore(tmp_path / "tasks"))
    task = service.create(subject="缺少解析器")
    service.bind_worktree(task_id=task.task_id, worktree="coder-one")

    with pytest.raises(TaskValidationError, match="没有配置工作区解析器"):
        service.claim(task_id=task.task_id, owner="coder")
