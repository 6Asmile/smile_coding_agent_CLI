"""Agent Team 领域异常。"""

from __future__ import annotations


class TeamError(Exception):
    """Agent Team 模块的基础异常。"""


class TeamValidationError(TeamError):
    """团队成员、消息或协议数据不符合契约。"""


class TeamMailboxError(TeamError):
    """Mailbox 创建、读取或持久化失败。"""


class TeamProtocolError(TeamError):
    """团队控制协议的状态或响应不合法。"""


class TeamWorktreeError(TeamError):
    """任务 Worktree 创建、校验或清理失败。"""

class TeamMemberNotFoundError(TeamError):
    """指定的团队成员不存在。"""


class TeamStateError(TeamError):
    """团队成员状态转换不合法。"""
