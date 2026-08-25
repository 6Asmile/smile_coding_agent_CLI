"""按工作区隔离 Harness 持久化状态的路径策略。"""

from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass
from pathlib import Path

# agent_loop.py 所在仓库仍沿用早期教学阶段创建的 .memory、.tasks 等目录，
# 防止升级工作区切换功能后丢失已有的 Learning Session 和 Memory。
LEGACY_CODING_AGENT_ROOT = Path(__file__).resolve().parent.parent


@dataclass(frozen=True, slots=True)
class WorkspaceStatePaths:
    """某个项目独享的 Harness 持久化目录。"""

    workspace_root: Path
    workspace_id: str
    state_root: Path
    memory_root: Path
    task_root: Path
    cron_root: Path
    mailbox_root: Path
    worktrees_root: Path
    workflow_root: Path
    session_namespace: str


def workspace_id_for(root: Path | str) -> str:
    """根据规范化绝对路径生成稳定、不可反推的短工作区 ID。"""

    normalized = str(Path(root).expanduser().resolve()).casefold()
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()[:16]


def user_state_home() -> Path:
    """返回不写入用户业务仓库的本地应用数据目录。"""

    local_app_data = os.environ.get("LOCALAPPDATA")
    if local_app_data:
        return Path(local_app_data) / "coding-agent"
    return Path.home() / ".local" / "share" / "coding-agent"


# 兼容本轮升级前的内部导入；新代码应使用公开函数 user_state_home。
_user_state_home = user_state_home


def workspace_state_paths(root: Path | str) -> WorkspaceStatePaths:
    """返回工作区状态根路径；不在这里执行文件写入。"""

    workspace_root = Path(root).expanduser().resolve()
    workspace_id = workspace_id_for(workspace_root)

    if workspace_root == LEGACY_CODING_AGENT_ROOT:
        state_root = LEGACY_CODING_AGENT_ROOT
        return WorkspaceStatePaths(
            workspace_root=workspace_root,
            workspace_id=workspace_id,
            state_root=state_root,
            memory_root=state_root / ".memory",
            task_root=state_root / ".tasks",
            cron_root=state_root / ".cron",
            mailbox_root=state_root / ".mailboxes",
            worktrees_root=state_root / ".worktrees",
            workflow_root=state_root / ".workflows",
            # 旧 Session Repository 的 name 没有命名空间，继续读取它。
            session_namespace="",
        )

    state_root = user_state_home() / "workspaces" / workspace_id
    return WorkspaceStatePaths(
        workspace_root=workspace_root,
        workspace_id=workspace_id,
        state_root=state_root,
        memory_root=state_root / "memory",
        task_root=state_root / "tasks",
        cron_root=state_root / "cron",
        mailbox_root=state_root / "mailboxes",
        worktrees_root=state_root / "worktrees",
        workflow_root=state_root / "workflows",
        session_namespace=f"workspace-{workspace_id}",
    )
