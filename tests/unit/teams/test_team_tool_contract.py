"""Lead 与 Teammate 工具能力边界测试。"""

from coding_agent.permissions import PermissionDecision, evaluate_tool_call
from coding_agent.tool_executor import execute_tool_with_hooks
from coding_agent.tool_schemas import TEAMMATE_TOOLS, TOOLS


def tool_names(tools: list[dict[str, object]]) -> set[str]:
    return {str(tool["name"]) for tool in tools}


def test_lead_and_teammate_have_distinct_tool_sets() -> None:
    lead_names = tool_names(TOOLS)
    teammate_names = tool_names(TEAMMATE_TOOLS)

    assert {
        "spawn_teammate",
        "list_teammates",
        "request_teammate_plan",
        "review_teammate_plan",
        "request_teammate_shutdown",
        "create_worktree",
    } <= lead_names
    assert "send_message" in teammate_names
    assert "submit_plan" in teammate_names
    assert "spawn_teammate" not in teammate_names
    assert "create_worktree" not in teammate_names
    assert "schedule_cron" not in teammate_names


def test_team_lifecycle_mutations_require_user_approval() -> None:
    for name in ("spawn_teammate", "create_worktree", "request_teammate_shutdown"):
        assert evaluate_tool_call(name, {}).decision is PermissionDecision.ASK


def test_lead_only_handler_rejects_forged_teammate_call() -> None:
    result, is_error = execute_tool_with_hooks(
        tool_call_id="call_team_boundary",
        tool_name="create_worktree",
        tool_input={"name": "forged", "task_id": "task_1234abcd"},
        agent_round=1,
        agent_name="coder",
        approval_callback=lambda *_arguments: True,
    )

    assert is_error is True
    assert result == "该工具仅允许 Lead 调用"
