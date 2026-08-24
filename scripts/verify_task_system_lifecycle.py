"""离线验证 S10 持久化任务图和状态机。"""

import sys
import tempfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from coding_agent.tasks.errors import (
    TaskRevisionConflictError,
    TaskValidationError,
)
from coding_agent.tasks.file_store import FileTaskStore
from coding_agent.tasks.models import TaskStatus
from coding_agent.tasks.service import TaskService


def check(condition: bool, message: str) -> None:
    """输出统一断言。"""

    if not condition:
        raise AssertionError(message)
    print(f"[PASS] {message}")


def expect_validation_error(callback: object, message: str) -> None:
    """确认调用会触发任务校验错误。"""

    try:
        callback()  # type: ignore[operator]
    except TaskValidationError:
        check(True, message)
        return
    raise AssertionError(message)


def main() -> None:
    """执行任务创建、依赖、认领、完成和恢复验证。"""

    with tempfile.TemporaryDirectory(prefix="coding-agent-task-") as temporary:
        root = Path(temporary) / ".tasks"
        store = FileTaskStore(root)
        service = TaskService(store)

        schema = service.create(
            subject="建立数据库 Schema",
            description="创建数据库表并确认迁移成功。",
        )
        api = service.create(subject="编写 API")
        tests = service.create(subject="编写测试")
        docs = service.create(subject="编写文档")

        check(len(service.list_all()) == 4, "四个任务节点已经持久化")
        check(
            all(task.status == TaskStatus.PENDING for task in service.list_all()),
            "新任务全部处于 pending",
        )

        api = service.add_dependencies(
            task_id=api.task_id,
            dependency_ids=[schema.task_id],
        )
        tests = service.add_dependencies(
            task_id=tests.task_id,
            dependency_ids=[api.task_id],
        )
        docs = service.add_dependencies(
            task_id=docs.task_id,
            dependency_ids=[schema.task_id],
        )
        check(api.blocked_by == (schema.task_id,), "API 正确依赖 Schema")
        check(tests.blocked_by == (api.task_id,), "测试正确依赖 API")
        check(docs.blocked_by == (schema.task_id,), "文档正确依赖 Schema")

        same_api = service.add_dependencies(
            task_id=api.task_id,
            dependency_ids=[schema.task_id, schema.task_id],
        )
        check(same_api.revision == api.revision, "重复依赖是幂等操作")

        expect_validation_error(
            lambda: service.add_dependencies(
                task_id=schema.task_id,
                dependency_ids=[schema.task_id],
            ),
            "自依赖被拒绝",
        )
        expect_validation_error(
            lambda: service.add_dependencies(
                task_id=schema.task_id,
                dependency_ids=[tests.task_id],
            ),
            "间接循环依赖被拒绝",
        )
        expect_validation_error(
            lambda: service.claim(task_id=api.task_id, owner="main-agent"),
            "前置任务未完成时禁止认领",
        )

        schema_in_progress = service.claim(
            task_id=schema.task_id,
            owner="main-agent",
        )
        check(
            schema_in_progress.status == TaskStatus.IN_PROGRESS,
            "就绪任务可以进入 in_progress",
        )
        check(schema_in_progress.owner == "main-agent", "认领时记录 owner")

        completed_schema, newly_ready = service.complete(
            task_id=schema.task_id,
            owner="main-agent",
        )
        check(
            completed_schema.status == TaskStatus.COMPLETED,
            "owner 可以完成自己认领的任务",
        )
        check(
            {task.task_id for task in newly_ready} == {api.task_id, docs.task_id},
            "完成 Schema 后同时解锁 API 和文档",
        )

        claimed_api = service.claim(task_id=api.task_id, owner="main-agent")
        expect_validation_error(
            lambda: service.complete(task_id=api.task_id, owner="other-agent"),
            "非 owner 不能完成任务",
        )
        check(
            service.get(api.task_id).status == TaskStatus.IN_PROGRESS,
            "错误 owner 不会修改磁盘状态",
        )

        # 新建 Store/Service 模拟 Python 进程重启后的恢复。
        restarted = TaskService(FileTaskStore(root))
        check(len(restarted.list_all()) == 4, "重启后可以恢复全部任务")
        check(
            restarted.get(schema.task_id).status == TaskStatus.COMPLETED,
            "重启后保留 completed 状态",
        )
        check(
            restarted.get(api.task_id).revision == claimed_api.revision,
            "重启后保留 revision",
        )

        stale_api = restarted.get(api.task_id)
        restarted.complete(task_id=api.task_id, owner="main-agent")
        try:
            store.replace(
                stale_api.evolved(status=TaskStatus.COMPLETED),
                expected_revision=stale_api.revision,
            )
        except TaskRevisionConflictError:
            check(True, "过期 revision 的覆盖写入被拒绝")
        else:
            raise AssertionError("过期 revision 的覆盖写入本应被拒绝")

        check(
            root.is_dir() and len(list(root.glob("task_*.json"))) == 4,
            "每条任务对应一个 JSON 文件",
        )

    print("\nTask System 生命周期离线验证通过")
    print("本次验证未调用 LLM，也未修改真实 .tasks")


if __name__ == "__main__":
    main()
