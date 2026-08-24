"""使用真实模型验证 S10 Task System 的两次根任务恢复链路。"""

import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from coding_agent.agent_loop import run_agent
from coding_agent.tasks.file_store import FileTaskStore
from coding_agent.tasks.models import TaskRecord, TaskStatus
from coding_agent.tasks.service import TaskService


def check(condition: bool, message: str) -> None:
    """输出统一断言。"""

    if not condition:
        raise AssertionError(message)
    print(f"[PASS] {message}")


def task_by_subject(tasks: list[TaskRecord], subject: str) -> TaskRecord:
    """按本次测试约定的精确标题取得唯一任务。"""

    matches = [task for task in tasks if task.subject == subject]
    if len(matches) != 1:
        raise AssertionError(
            f"任务标题 {subject!r} 应当且只能出现一次，实际 {len(matches)} 次"
        )
    return matches[0]


def main() -> None:
    """运行两次独立 run_agent，验证真实模型可以恢复任务图。"""

    with tempfile.TemporaryDirectory(prefix="coding-agent-task-online-") as temporary:
        state_root = Path(temporary)
        task_root = state_root / ".tasks"
        memory_root = state_root / ".memory"

        # 在线测试使用临时 Harness 状态，避免污染项目真实 Memory 和 Task Board。
        with (
            patch("coding_agent.agent_loop.DEFAULT_TASK_ROOT", task_root),
            patch("coding_agent.agent_loop.DEFAULT_MEMORY_ROOT", memory_root),
        ):
            first_answer = run_agent(
                """
这是 S10 Task System 在线验证。不要读取或修改工作区文件，也不要调用 Explorer。

请严格执行：
1. 使用 create_task 创建且只创建以下四条持久化任务，标题必须完全一致：
   - 建立数据库 Schema
   - 编写 API
   - 编写测试
   - 编写文档
2. 必须先创建全部节点；收到真实 task_id 后，再在下一轮使用 update_task 建立依赖：
   - 编写 API blockedBy 建立数据库 Schema
   - 编写测试 blockedBy 编写 API
   - 编写文档 blockedBy 建立数据库 Schema
3. 使用 list_tasks 核对任务图。
4. 认领并完成“建立数据库 Schema”。
5. 再次使用 list_tasks，说明哪些任务刚刚解锁，然后结束。
不要完成其他三个任务。
""".strip()
            )

            print("\n===== 第一根任务最终答案 =====")
            print(first_answer)

            first_service = TaskService(FileTaskStore(task_root))
            first_tasks = first_service.list_all()
            check(len(first_tasks) == 4, "第一根任务创建了且只创建了四个节点")

            schema = task_by_subject(first_tasks, "建立数据库 Schema")
            api = task_by_subject(first_tasks, "编写 API")
            tests = task_by_subject(first_tasks, "编写测试")
            docs = task_by_subject(first_tasks, "编写文档")

            check(schema.status == TaskStatus.COMPLETED, "Schema 已完成")
            check(api.blocked_by == (schema.task_id,), "API 依赖 Schema")
            check(tests.blocked_by == (api.task_id,), "测试依赖 API")
            check(docs.blocked_by == (schema.task_id,), "文档依赖 Schema")
            check(api.status == TaskStatus.PENDING, "API 尚未被提前完成")
            check(docs.status == TaskStatus.PENDING, "文档尚未被提前完成")
            check(tests.status == TaskStatus.PENDING, "测试尚未被提前完成")
            check(first_service.can_start(api.task_id), "Schema 完成后 API 已解锁")
            check(first_service.can_start(docs.task_id), "Schema 完成后文档已解锁")
            check(not first_service.can_start(tests.task_id), "API 完成前测试仍被阻塞")

            # 第二次 run_agent 会重新创建 TaskService，但继续读取同一个磁盘目录。
            second_answer = run_agent(
                """
这是新的根任务。不要读取或修改工作区文件，也不要调用 Explorer。

请先使用 list_tasks 恢复上一根任务留下的持久化任务板，不能创建新任务，也不能猜测 ID。
找到标题严格等于“编写 API”的任务，确认它已经解除阻塞后认领并完成它。
完成后再次列出任务板，确认“编写测试”已经解锁，然后结束。
不要完成“编写测试”或“编写文档”。
""".strip()
            )

            print("\n===== 第二根任务最终答案 =====")
            print(second_answer)

            restarted_service = TaskService(FileTaskStore(task_root))
            restarted_tasks = restarted_service.list_all()
            check(len(restarted_tasks) == 4, "第二根任务没有重复创建节点")

            resumed_api = task_by_subject(restarted_tasks, "编写 API")
            resumed_tests = task_by_subject(restarted_tasks, "编写测试")
            resumed_docs = task_by_subject(restarted_tasks, "编写文档")
            check(resumed_api.task_id == api.task_id, "第二根任务复用了原 API ID")
            check(resumed_api.status == TaskStatus.COMPLETED, "第二根任务完成了 API")
            check(restarted_service.can_start(resumed_tests.task_id), "API 完成后测试已解锁")
            check(resumed_tests.status == TaskStatus.PENDING, "测试尚未被提前完成")
            check(resumed_docs.status == TaskStatus.PENDING, "文档尚未被提前完成")

    print("\nTask System 真实模型在线验证通过")
    print("临时 Task Store 和 Memory Store 已自动删除")


if __name__ == "__main__":
    main()
