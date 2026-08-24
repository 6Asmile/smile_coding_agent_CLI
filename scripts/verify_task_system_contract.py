"""离线验证 S10 工具契约、权限和 Harness 接入。"""

import json
import sys
import tempfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from coding_agent.agent_loop import BASE_SYSTEM_PROMPT, DEFAULT_TASK_ROOT
from coding_agent.permissions import (
    PermissionDecision,
    evaluate_tool_call,
)
from coding_agent.tasks.file_store import FileTaskStore
from coding_agent.tasks.models import TaskStatus
from coding_agent.tasks.service import TaskService
from coding_agent.tool_executor import TOOL_HANDLERS, execute_tool_with_hooks
from coding_agent.tool_schemas import TOOLS

TASK_TOOL_NAMES = {
    "create_task",
    "update_task",
    "list_tasks",
    "get_task",
    "claim_task",
    "complete_task",
}


def check(condition: bool, message: str) -> None:
    """输出统一断言。"""

    if not condition:
        raise AssertionError(message)
    print(f"[PASS] {message}")


def tool_schema(name: str) -> dict[str, object]:
    """按名称取得工具 Schema。"""

    return next(tool for tool in TOOLS if tool["name"] == name)


def run_tool(
    *,
    service: TaskService,
    name: str,
    tool_input: dict[str, object],
    agent_name: str = "main-agent",
) -> tuple[str, bool]:
    """通过真实 Hook 执行链调用任务工具。"""

    return execute_tool_with_hooks(
        tool_call_id=f"task-contract-{name}",
        tool_name=name,
        tool_input=tool_input,
        agent_round=1,
        approval_callback=None,
        task_service=service,
        agent_name=agent_name,
    )


def main() -> None:
    """执行任务工具的静态和动态契约验证。"""

    registered_schemas = {tool["name"] for tool in TOOLS}
    check(TASK_TOOL_NAMES <= registered_schemas, "六个任务工具 Schema 已注册")
    check(TASK_TOOL_NAMES <= set(TOOL_HANDLERS), "六个任务 Handler 已注册")

    for name in TASK_TOOL_NAMES:
        schema = tool_schema(name)["input_schema"]
        check(schema["additionalProperties"] is False, f"{name} 禁止额外参数")

    check(
        set(tool_schema("claim_task")["input_schema"]["properties"]) == {"task_id"},
        "claim_task 不向模型暴露 owner",
    )
    check(
        set(tool_schema("complete_task")["input_schema"]["properties"])
        == {"task_id"},
        "complete_task 不向模型暴露 owner",
    )
    check(
        evaluate_tool_call("list_tasks", {}).decision == PermissionDecision.ALLOW,
        "任务列表工具自动放行",
    )
    check(
        evaluate_tool_call("create_task", {"subject": "测试"}).decision
        == PermissionDecision.ALLOW,
        "Harness 内部任务写入不弹出工作区文件审批",
    )
    check("update_plan 是当前一次运行" in BASE_SYSTEM_PROMPT, "提示词区分 Plan 与 Task")
    check("必须先创建全部节点" in BASE_SYSTEM_PROMPT, "提示词包含两阶段建图规则")
    check(DEFAULT_TASK_ROOT.name == ".tasks", "Agent 默认任务目录为 .tasks")

    with tempfile.TemporaryDirectory(prefix="coding-agent-task-contract-") as temporary:
        service = TaskService(FileTaskStore(Path(temporary) / ".tasks"))

        created_text, is_error = run_tool(
            service=service,
            name="create_task",
            tool_input={"subject": "工具链任务", "description": "验证 Handler"},
        )
        check(not is_error and created_text.startswith("已创建 task_"), "创建工具执行成功")
        task = service.list_all()[0]

        listed_text, is_error = run_tool(
            service=service,
            name="list_tasks",
            tool_input={},
        )
        check(not is_error and task.task_id in listed_text, "列表工具返回真实任务 ID")

        detail_text, is_error = run_tool(
            service=service,
            name="get_task",
            tool_input={"task_id": task.task_id},
        )
        check(
            not is_error and json.loads(detail_text)["id"] == task.task_id,
            "详情工具返回合法任务 JSON",
        )

        claimed_text, is_error = run_tool(
            service=service,
            name="claim_task",
            tool_input={"task_id": task.task_id},
            agent_name="verified-agent",
        )
        claimed = service.get(task.task_id)
        check(not is_error and "已认领" in claimed_text, "认领工具执行成功")
        check(claimed.owner == "verified-agent", "owner 来自 Harness 真实 Agent 身份")
        check(claimed.status == TaskStatus.IN_PROGRESS, "认领后状态持久化")

        completed_text, is_error = run_tool(
            service=service,
            name="complete_task",
            tool_input={"task_id": task.task_id},
            agent_name="verified-agent",
        )
        check(not is_error and "已完成" in completed_text, "完成工具执行成功")
        check(
            service.get(task.task_id).status == TaskStatus.COMPLETED,
            "完成后状态持久化",
        )

    print("\nTask System Harness 契约离线验证通过")
    print("本次验证未调用 LLM，也未修改真实 .tasks")


if __name__ == "__main__":
    main()
