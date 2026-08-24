"""Coding Agent 后台 Job 子系统。"""

from coding_agent.background.local_runner import (
    LocalCommandRunner,
)
from coding_agent.background.manager import (
    BackgroundManager,
    generate_background_job_id,
)
from coding_agent.background.models import (
    BackgroundJob,
    BackgroundJobStatus,
)
from coding_agent.background.notifications import (
    MAX_BACKGROUND_NOTIFICATION_OUTPUT_CHARS,
    format_background_job_notification,
    format_background_notifications,
)
from coding_agent.background.runner import (
    BackgroundRunner,
    BackgroundRunResult,
)

__all__ = [
    "MAX_BACKGROUND_NOTIFICATION_OUTPUT_CHARS",
    "BackgroundJob",
    "BackgroundJobStatus",
    "BackgroundManager",
    "BackgroundRunResult",
    "BackgroundRunner",
    "LocalCommandRunner",
    "format_background_job_notification",
    "format_background_notifications",
    "generate_background_job_id",
]
