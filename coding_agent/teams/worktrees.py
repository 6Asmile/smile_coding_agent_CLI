"""S13 任务级 Git Worktree 生命周期管理。"""

from __future__ import annotations

import subprocess
from dataclasses import dataclass
from pathlib import Path
from threading import RLock

from filelock import FileLock, Timeout

from coding_agent.tasks.errors import TaskSystemError
from coding_agent.tasks.models import TaskRecord, TaskStatus, validate_worktree_name
from coding_agent.tasks.service import TaskService
from coding_agent.teams.errors import TeamWorktreeError

DEFAULT_GIT_TIMEOUT_SECONDS = 30.0
MAX_GIT_OUTPUT_CHARS = 8_000


@dataclass(frozen=True, slots=True)
class WorktreeBinding:
    """经过 Git 和目录双重校验的 Worktree 绑定。"""

    name: str
    branch: str
    checkout_root: Path
    workspace_root: Path


class WorktreeManager:
    """
    创建、验证和宿主侧清理任务 Worktree。

    Worktree 只解决 Git 工作目录隔离，不是安全沙箱。命令权限、文件边界和
    资源限制仍由 Harness 的其他层负责。
    """

    def __init__(
        self,
        *,
        repository_root: Path,
        worktrees_root: Path,
        workspace_relative_path: Path,
        git_timeout_seconds: float = DEFAULT_GIT_TIMEOUT_SECONDS,
    ) -> None:
        self.repository_root = repository_root.resolve()
        self.worktrees_root = worktrees_root.resolve()
        self.workspace_relative_path = Path(workspace_relative_path)
        self.git_timeout_seconds = float(git_timeout_seconds)
        self._thread_lock = RLock()
        self._file_lock = FileLock(str(self.worktrees_root.parent / ".worktrees.lock"))

        if not self.repository_root.is_dir():
            raise TeamWorktreeError(f"Git 仓库目录不存在：{self.repository_root}")
        if self.workspace_relative_path.is_absolute() or ".." in self.workspace_relative_path.parts:
            raise TeamWorktreeError("workspace_relative_path 必须是仓库内相对路径")
        if self.git_timeout_seconds <= 0:
            raise TeamWorktreeError("git_timeout_seconds 必须大于 0")

        actual_root = self._git("rev-parse", "--show-toplevel").strip()
        if Path(actual_root).resolve() != self.repository_root:
            raise TeamWorktreeError(
                f"repository_root 不是 Git 顶层目录：{self.repository_root}"
            )

    def _git(self, *arguments: str, cwd: Path | None = None) -> str:
        """使用 argv 方式调用 Git，并限制时间与返回内容。"""

        try:
            completed = subprocess.run(
                ["git", *arguments],
                cwd=cwd or self.repository_root,
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=self.git_timeout_seconds,
                check=False,
            )
        except (OSError, subprocess.TimeoutExpired) as error:
            raise TeamWorktreeError(f"Git 命令执行失败：git {' '.join(arguments)}") from error

        output = (completed.stdout + completed.stderr).strip()
        if completed.returncode != 0:
            raise TeamWorktreeError(
                f"Git 命令失败（exit={completed.returncode}）："
                f"{output[:MAX_GIT_OUTPUT_CHARS]}"
            )
        return output[:MAX_GIT_OUTPUT_CHARS]

    @staticmethod
    def _branch_for(name: str) -> str:
        return f"agent/{name}"

    def _binding_paths(self, name: object) -> WorktreeBinding:
        normalized_name = validate_worktree_name(name)
        assert normalized_name is not None
        checkout_root = (self.worktrees_root / normalized_name).resolve()
        if checkout_root.parent != self.worktrees_root:
            raise TeamWorktreeError("Worktree 路径越过配置根目录")
        return WorktreeBinding(
            name=normalized_name,
            branch=self._branch_for(normalized_name),
            checkout_root=checkout_root,
            workspace_root=(checkout_root / self.workspace_relative_path).resolve(),
        )

    def create_for_task(
        self,
        *,
        name: object,
        task_id: object,
        task_service: TaskService,
    ) -> tuple[TaskRecord, WorktreeBinding]:
        """创建新分支 Worktree，并把它原子绑定到尚未认领的任务。"""

        binding = self._binding_paths(name)
        task = task_service.get(task_id)
        if task.status is not TaskStatus.PENDING or task.owner is not None:
            raise TeamWorktreeError("只有 pending 且未认领的任务可以创建 Worktree")
        if task.worktree is not None:
            raise TeamWorktreeError(f"任务已经绑定 Worktree：{task.worktree}")

        self.worktrees_root.mkdir(parents=True, exist_ok=True)
        try:
            with self._thread_lock, self._file_lock.acquire(timeout=10):
                if binding.checkout_root.exists():
                    raise TeamWorktreeError(f"Worktree 目录已经存在：{binding.checkout_root}")
                self._git(
                    "worktree",
                    "add",
                    str(binding.checkout_root),
                    "-b",
                    binding.branch,
                    "HEAD",
                )
                try:
                    updated = task_service.bind_worktree(
                        task_id=task.task_id,
                        worktree=binding.name,
                    )
                except (TaskSystemError, OSError):
                    # Git 已经创建成功而任务绑定失败时保留现场，防止自动清理
                    # 意外删除用户改动；错误信息引导宿主人工恢复。
                    raise TeamWorktreeError(
                        "Worktree 已创建，但任务绑定失败；已保留目录和分支供恢复："
                        f"{binding.checkout_root}"
                    )
        except Timeout as error:
            raise TeamWorktreeError("等待 Worktree 生命周期锁超时") from error

        return updated, self.resolve_binding(updated)

    def resolve_binding(self, task: TaskRecord) -> WorktreeBinding:
        """严格校验任务绑定；任一条件不符都失败，不回退默认工作区。"""

        if task.worktree is None:
            raise TeamWorktreeError(f"任务 {task.task_id} 没有绑定 Worktree")

        binding = self._binding_paths(task.worktree)
        if not binding.checkout_root.is_dir():
            raise TeamWorktreeError(f"绑定的 Worktree 目录不存在：{binding.checkout_root}")

        actual_root = self._git(
            "rev-parse",
            "--show-toplevel",
            cwd=binding.checkout_root,
        ).strip()
        if Path(actual_root).resolve() != binding.checkout_root:
            raise TeamWorktreeError("绑定目录不是预期的 Git Worktree 根目录")

        actual_branch = self._git(
            "branch",
            "--show-current",
            cwd=binding.checkout_root,
        ).strip()
        if actual_branch != binding.branch:
            raise TeamWorktreeError(
                f"Worktree 分支不匹配：期望 {binding.branch}，实际 {actual_branch!r}"
            )
        if not binding.workspace_root.is_dir():
            raise TeamWorktreeError(
                f"Worktree 中缺少 Agent 工作区：{binding.workspace_root}"
            )
        return binding

    def resolve_task_workspace(self, task: TaskRecord) -> Path:
        """供 TaskService 作为 fail-closed workspace_resolver 使用。"""

        return self.resolve_binding(task).workspace_root

    def remove_completed_task(
        self,
        *,
        task_id: object,
        task_service: TaskService,
        discard_changes: bool = False,
    ) -> TaskRecord:
        """
        宿主侧清理已完成任务的 Worktree；对应分支保留。

        该方法故意不注册成模型工具。默认发现未提交改动会拒绝，只有宿主明确
        传入 discard_changes=True 才允许强制移除。
        """

        task = task_service.get(task_id)
        if task.status is not TaskStatus.COMPLETED:
            raise TeamWorktreeError("只能清理 completed 任务的 Worktree")
        binding = self.resolve_binding(task)

        changes = self._git("status", "--porcelain", cwd=binding.checkout_root)
        if changes and not discard_changes:
            raise TeamWorktreeError("Worktree 含未提交改动，默认拒绝清理")

        try:
            with self._thread_lock, self._file_lock.acquire(timeout=10):
                arguments = ["worktree", "remove"]
                if discard_changes:
                    arguments.append("--force")
                arguments.append(str(binding.checkout_root))
                self._git(*arguments)
                self._git("worktree", "prune")
                return task_service.unbind_worktree(
                    task_id=task.task_id,
                    expected_worktree=binding.name,
                )
        except Timeout as error:
            raise TeamWorktreeError("等待 Worktree 生命周期锁超时") from error
