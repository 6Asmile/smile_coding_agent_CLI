"""Agent Team 协作运行时。"""

from coding_agent.teams.errors import (
    TeamError,
    TeamMailboxError,
    TeamMemberNotFoundError,
    TeamProtocolError,
    TeamStateError,
    TeamValidationError,
    TeamWorktreeError,
)
from coding_agent.teams.file_mailbox import (
    FileMessageBus,
)
from coding_agent.teams.models import (
    TeamMessage,
    TeamMessageKind,
)
from coding_agent.teams.protocols import (
    PlanGateRecord,
    PlanGateStatus,
    TeamPlanGateHook,
    TeamProtocolKind,
    TeamProtocolManager,
    TeamProtocolRecord,
    TeamProtocolStatus,
)
from coding_agent.teams.registry import (
    TeammateRecord,
    TeammateStatus,
    TeamRegistry,
)
from coding_agent.teams.runtime import (
    TeammateRuntime,
    TeammateRuntimeContext,
    TeammateWorker,
)
from coding_agent.teams.worker_loop import (
    TeammateExecutionResult,
    TeammateWorkerLoop,
    TeammateWorkItem,
)
from coding_agent.teams.worktrees import WorktreeBinding, WorktreeManager

__all__ = [
    "FileMessageBus",
    "PlanGateRecord",
    "PlanGateStatus",
    "TeamError",
    "TeamMailboxError",
    "TeamMemberNotFoundError",
    "TeamMessage",
    "TeamMessageKind",
    "TeamPlanGateHook",
    "TeamProtocolError",
    "TeamProtocolKind",
    "TeamProtocolManager",
    "TeamProtocolRecord",
    "TeamProtocolStatus",
    "TeamRegistry",
    "TeamStateError",
    "TeamValidationError",
    "TeamWorktreeError",
    "TeammateExecutionResult",
    "TeammateRecord",
    "TeammateRuntime",
    "TeammateRuntimeContext",
    "TeammateStatus",
    "TeammateWorkItem",
    "TeammateWorker",
    "TeammateWorkerLoop",
    "WorktreeBinding",
    "WorktreeManager",
]
