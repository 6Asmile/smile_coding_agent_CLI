"""内建工具参数必须在人工审批之前通过 Host 校验。"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from coding_agent import workspace_tools
from coding_agent.agent_loop import (
    DEFAULT_TOOL_ENABLED_MAX_TOKENS,
    FILE_CREATION_TOOL_ENABLED_MAX_TOKENS,
    LONG_FORM_DOCUMENT_TOOL_ENABLED_MAX_TOKENS,
    format_model_response_diagnostics,
    needs_long_tool_input_repair,
    select_tool_enabled_max_tokens,
)
from coding_agent.tool_executor import execute_tool_with_hooks
from coding_agent.tool_validation import validate_builtin_tool_input


def test_missing_write_parameters_are_rejected_before_approval() -> None:
    """畸形 write_file 不能消耗用户的一次 y/n 审批。"""

    approval_calls = 0

    def unexpected_approval(*_arguments: object) -> bool:
        nonlocal approval_calls
        approval_calls += 1
        return True

    result, is_error = execute_tool_with_hooks(
        tool_call_id="call_empty_write",
        tool_name="write_file",
        tool_input={},
        agent_round=1,
        approval_callback=unexpected_approval,
    )

    assert is_error is True
    assert result == "工具参数校验失败：write_file 缺少必填参数：path、content"
    assert approval_calls == 0


def test_unknown_write_parameter_is_rejected_before_approval() -> None:
    """additionalProperties=false 也必须由 Host 强制执行。"""

    result, is_error = execute_tool_with_hooks(
        tool_call_id="call_unknown_write_argument",
        tool_name="write_file",
        tool_input={"path": "note.md", "content": "内容", "unsafe": True},
        agent_round=1,
        approval_callback=lambda *_arguments: pytest.fail("不应请求审批"),
    )

    assert is_error is True
    assert result == "工具参数校验失败：write_file 包含不允许的参数：unsafe"


def test_empty_write_path_or_content_is_rejected_before_approval() -> None:
    """required 只检查字段存在，minLength 还必须拒绝空字符串。"""

    error = validate_builtin_tool_input(
        "write_file",
        {"path": "", "content": ""},
    )

    assert error == "工具参数校验失败：write_file.path 不能为空"


def test_valid_write_still_requires_and_uses_approval(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """参数校验不能成为绕过原有写入审批的后门。"""

    monkeypatch.setattr(workspace_tools, "WORKSPACE_ROOT", tmp_path)
    approval_calls: list[tuple[str, dict[str, object], str]] = []

    def approve(
        tool_name: str,
        tool_input: dict[str, object],
        reason: str,
    ) -> bool:
        approval_calls.append((tool_name, tool_input, reason))
        return True

    result, is_error = execute_tool_with_hooks(
        tool_call_id="call_valid_write",
        tool_name="write_file",
        tool_input={"path": "note.md", "content": "经过审批的内容"},
        agent_round=1,
        approval_callback=approve,
    )

    assert is_error is False
    assert "文件创建成功" in result
    assert (tmp_path / "note.md").read_text(encoding="utf-8") == "经过审批的内容"
    assert approval_calls[0][0] == "write_file"


def test_nested_schema_errors_are_reported_before_handler_dispatch() -> None:
    """Host 校验覆盖数组中的嵌套对象，不能只检查最外层字段。"""

    error = validate_builtin_tool_input(
        "update_plan",
        {
            "items": [
                {
                    "id": "1",
                    "content": "创建文档",
                    "status": "not-a-status",
                }
            ]
        },
    )

    assert error == (
        "工具参数校验失败：update_plan.items[0].status "
        "必须是允许值之一：pending, in_progress, completed"
    )


def test_tool_output_budget_is_scaled_for_natural_language_file_creation() -> None:
    """用户只描述目标时，Host 仍应为完整 Tool Use 参数预留足够输出预算。"""

    assert select_tool_enabled_max_tokens("请读取 hello.py 并说明作用") == (
        DEFAULT_TOOL_ENABLED_MAX_TOKENS
    )
    assert select_tool_enabled_max_tokens("请创建 calculator.py，实现加法函数") == (
        FILE_CREATION_TOOL_ENABLED_MAX_TOKENS
    )
    assert select_tool_enabled_max_tokens(
        "在工作区创建一篇 Markdown 文章，用 Mermaid 说明 MemGPT 架构"
    ) == LONG_FORM_DOCUMENT_TOOL_ENABLED_MAX_TOKENS


def test_continuation_inherits_pending_long_write_budget() -> None:
    """“继续”不能让上一轮未完成的长文档写入退回 1k 输出预算。"""

    recent_messages = [
        {
            "role": "assistant",
            "content": (
                "Markdown 报告 workspaces/s01/context_report.md 未能创建；"
                "write_file 缺少必填参数 path、content。"
            ),
        }
    ]

    assert select_tool_enabled_max_tokens(
        "继续完成",
        recent_messages=recent_messages,
    ) == LONG_FORM_DOCUMENT_TOOL_ENABLED_MAX_TOKENS
    assert select_tool_enabled_max_tokens(
        "请解释 hello 函数",
        recent_messages=recent_messages,
    ) == DEFAULT_TOOL_ENABLED_MAX_TOKENS


def test_long_write_schema_failure_requests_one_repair_round() -> None:
    """只为 write/edit 缺少长参数的错误启动自动修复。"""

    write_call = SimpleNamespace(name="write_file", input={})
    write_error = {
        "type": "tool_result",
        "content": "工具参数校验失败：write_file 缺少必填参数：path、content",
        "is_error": True,
    }

    assert needs_long_tool_input_repair(
        tool_use_blocks=[write_call],
        tool_result_blocks=[write_error],
    ) is True
    assert needs_long_tool_input_repair(
        tool_use_blocks=[SimpleNamespace(name="list_files", input={})],
        tool_result_blocks=[
            {
                "type": "tool_result",
                "content": "工具参数校验失败：list_files 包含不允许的参数：foo",
                "is_error": True,
            }
        ],
    ) is False


def test_model_response_diagnostics_expose_truncation_evidence() -> None:
    """运行日志要能直接判断响应是否撞上了模型输出上限。"""

    response = SimpleNamespace(
        stop_reason="max_tokens",
        usage=SimpleNamespace(input_tokens=1234, output_tokens=8192),
    )

    diagnostics = format_model_response_diagnostics(
        response,
        configured_max_tokens=8192,
    )

    assert "stop_reason=max_tokens" in diagnostics
    assert "input_tokens=1234" in diagnostics
    assert "output_tokens=8192" in diagnostics
    assert "configured_max_tokens=8192" in diagnostics
