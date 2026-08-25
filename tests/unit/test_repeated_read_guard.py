"""同一根任务中的重复文件读取需要受到硬约束。"""

from __future__ import annotations

from coding_agent.hooks import RepeatedReadGuardHook, ToolCallContext


def make_context(
    *,
    call_id: str,
    path: str = "hello.py",
    start_line: int = 1,
    max_lines: int = 200,
) -> ToolCallContext:
    """构造最小只读工具上下文。"""

    return ToolCallContext(
        tool_call_id=call_id,
        tool_name="read_file",
        tool_input={
            "path": path,
            "start_line": start_line,
            "max_lines": max_lines,
        },
        agent_round=1,
    )


def test_third_identical_read_is_blocked() -> None:
    """前两次相同读取可执行，第三次必须要求复用已有证据。"""

    guard = RepeatedReadGuardHook(max_identical_reads=2)

    assert guard.before_tool(make_context(call_id="read-1")) is None
    assert guard.before_tool(make_context(call_id="read-2")) is None

    result = guard.before_tool(make_context(call_id="read-3"))

    assert result is not None
    assert result.blocked is True
    assert "重复读取门禁" in result.reason
    assert "hello.py" in result.reason


def test_different_file_range_has_independent_budget() -> None:
    """翻页读取不是重复调用，应拥有独立额度。"""

    guard = RepeatedReadGuardHook(max_identical_reads=1)

    assert guard.before_tool(make_context(call_id="read-1")) is None
    assert guard.before_tool(
        make_context(call_id="read-2", start_line=201),
    ) is None


def test_non_read_tool_is_not_affected() -> None:
    """重复读取门禁不能误伤写入或其他工具。"""

    guard = RepeatedReadGuardHook(max_identical_reads=1)
    context = ToolCallContext(
        tool_call_id="write-1",
        tool_name="write_file",
        tool_input={"path": "note.md", "content": "内容"},
        agent_round=1,
    )

    assert guard.before_tool(context) is None
