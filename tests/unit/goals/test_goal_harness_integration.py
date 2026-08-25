"""S17 Goal Stop Gate 与主 Agent Loop 的最小集成验收。"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any

from coding_agent import agent_loop
from coding_agent.background.lifecycle import (
    BackgroundStopOutcome,
    BackgroundStopStatus,
)
from coding_agent.context.pipeline import ContextPipelineResult
from coding_agent.goals import (
    GoalController,
    GoalEvaluation,
)
from coding_agent.harness import AgentSession
from coding_agent.hooks import create_default_hook_registry


@dataclass
class _TextBlock:
    """模拟模型返回的纯文本 Block。"""

    text: str
    type: str = "text"


@dataclass
class _Response:
    """模拟主模型响应。"""

    content: list[Any]


@dataclass
class _ToolUseBlock:
    """模拟模型遗漏参数时返回的 Tool Use Block。"""

    id: str
    name: str
    input: dict[str, Any]
    type: str = "tool_use"


class _SequenceGoalEvaluator:
    """按预设顺序返回完成度，避免离线测试调用真实模型。"""

    def __init__(self, evaluations: list[GoalEvaluation]) -> None:
        self._evaluations = iter(evaluations)
        self.calls = 0

    async def evaluate(
        self,
        *,
        condition: str,
        messages: list[dict[str, Any]],
    ) -> GoalEvaluation:
        del condition, messages
        self.calls += 1
        return next(self._evaluations)


def _install_minimal_agent_loop_fakes(
    monkeypatch: Any,
    responses: list[_Response],
    *,
    captured_initial_messages: list[list[dict[str, Any]]] | None = None,
) -> None:
    """替换与本断言无关的外部依赖，仅保留真实主循环控制流。"""

    def fake_factory(user_query: str, **kwargs: Any) -> Any:
        initial_messages = kwargs.get("initial_messages")
        messages = (
            deepcopy(initial_messages)
            if initial_messages is not None
            else [{"role": "user", "content": user_query}]
        )
        if captured_initial_messages is not None:
            captured_initial_messages.append(deepcopy(messages))

        return SimpleNamespace(
            hook_registry=create_default_hook_registry(),
            mcp_registry=object(),
            skill_loader=SimpleNamespace(catalog=lambda: ""),
            memory_store=object(),
            plan_store=SimpleNamespace(has_active_plan=False),
            task_service=object(),
            background_manager=SimpleNamespace(has_running_jobs=False),
            plan_reminder_tracker=SimpleNamespace(
                observe_tool_round=lambda **_: None
            ),
            explorer_delegator=SimpleNamespace(delegate=lambda _prompt: ""),
            messages=messages,
            team_wait_timed_out=False,
            workflow_service=None,
        )

    model_responses = iter(responses)
    monkeypatch.setattr(agent_loop, "create_agent_runtime_context", fake_factory)
    monkeypatch.setattr(
        agent_loop,
        "get_settings",
        lambda: SimpleNamespace(model_id="offline-model"),
    )
    monkeypatch.setattr(agent_loop, "create_model_client", list)
    monkeypatch.setattr(
        agent_loop,
        "create_default_workflow_service",
        lambda **_: SimpleNamespace(catalog_text=lambda: ""),
    )
    monkeypatch.setattr(agent_loop, "create_memory_selector", lambda **_: object())
    monkeypatch.setattr(agent_loop, "create_memory_extractor", lambda **_: object())
    monkeypatch.setattr(agent_loop, "create_memory_consolidator", lambda **_: object())
    monkeypatch.setattr(agent_loop, "create_summary_generator", lambda **_: None)
    monkeypatch.setattr(
        agent_loop,
        "recall_memory_context",
        lambda *_, **__: SimpleNamespace(
            selection=SimpleNamespace(strategy="offline", entries=(), fallback_reason=None),
            recall=SimpleNamespace(
                context_text="",
                used_chars=0,
                memories=(),
                omitted_record_ids=(),
            ),
            index_rebuilt=False,
            recovery_attempts=0,
        ),
    )
    monkeypatch.setattr(
        agent_loop,
        "build_tool_runtime_snapshot",
        lambda **_: SimpleNamespace(to_model_tools=list, mcp_tool_pool={}),
    )
    monkeypatch.setattr(
        agent_loop,
        "apply_context_pipeline",
        lambda *, messages, **__: ContextPipelineResult(
            messages=messages,
            actions=(),
            original_chars=0,
            kept_chars=0,
            summary_compacted=False,
            transcript_paths=(),
        ),
    )
    monkeypatch.setattr(
        agent_loop,
        "request_tool_enabled_response",
        lambda **_: next(model_responses),
    )
    monkeypatch.setattr(
        agent_loop,
        "inject_available_background_notifications",
        lambda **_: (),
    )
    monkeypatch.setattr(
        agent_loop,
        "settle_background_jobs_before_stop",
        lambda **_: BackgroundStopOutcome(
            status=BackgroundStopStatus.CLEAR,
            injected_jobs=(),
            running_jobs=(),
        ),
    )
    monkeypatch.setattr(agent_loop, "run_memory_extraction_safely", lambda **_: None)


def test_goal_stop_gate_blocks_then_allows_verified_completion(monkeypatch: Any) -> None:
    """模型第一次想结束但证据不足时，Harness 必须强制继续下一轮。"""

    _install_minimal_agent_loop_fakes(
        monkeypatch,
        [
            _Response([_TextBlock("我已经完成。")]),
            _Response([_TextBlock("已读取 hello.py，并确认返回值。")]),
        ],
    )
    evaluator = _SequenceGoalEvaluator(
        [
            GoalEvaluation(ok=False, reason="还没有读取文件的真实证据", impossible=False),
            GoalEvaluation(ok=True, reason="最终回答已经引用读取结果", impossible=False),
        ]
    )
    session = AgentSession(goal_controller=GoalController(evaluator=evaluator))
    session.goal_controller.set_goal("读取 hello.py 并确认 hello() 返回值")

    answer = agent_loop.run_agent("请执行当前 Goal", session=session)

    assert answer == "已读取 hello.py，并确认返回值。"
    assert evaluator.calls == 2
    assert session.goal_controller.status().active is False
    assert any(
        "还没有读取文件的真实证据" in str(message["content"])
        for message in session.messages
        if message["role"] == "user"
    )


def test_active_goal_is_visible_to_main_agent_as_harness_context() -> None:
    """主模型首轮必须看到 Goal 正文，不能依赖模型在工作区猜测会话状态。"""

    evaluator = _SequenceGoalEvaluator([])
    controller = GoalController(evaluator=evaluator)
    controller.set_goal("读取 hello.py 并报告返回值")

    prompt = agent_loop.build_goal_aware_user_query(
        "执行当前任务",
        goal_controller=controller,
    )

    assert "<harness_active_goal>" in prompt
    assert "读取 hello.py 并报告返回值" in prompt
    assert "不得在工作区中查找" in prompt


def test_goal_control_metadata_is_excluded_from_long_term_memory_input() -> None:
    """会话 Goal 与 Stop Boundary 都是暂态控制信息，不能进入跨会话 Memory。"""

    sanitized = agent_loop.exclude_goal_control_metadata_from_memory(
        [
            {
                "role": "user",
                "content": (
                    "请读取 hello.py\n\n"
                    "<harness_active_goal>\n"
                    "完成条件：报告 hello() 的返回值\n"
                    "</harness_active_goal>"
                ),
            },
            {
                "role": "user",
                "content": (
                    "<goal_harness_boundary>\n"
                    "Goal 本轮停止原因：evaluation_limit\n"
                    "</goal_harness_boundary>"
                ),
            },
            {"role": "assistant", "content": "hello() 返回 Hello, Coding Agent!"},
        ]
    )

    assert sanitized == [
        {"role": "user", "content": "请读取 hello.py"},
        {"role": "assistant", "content": "hello() 返回 Hello, Coding Agent!"},
    ]


def test_normal_session_carries_previous_dialogue_into_next_run(
    monkeypatch: Any,
) -> None:
    """普通连续对话也必须把前一轮消息真实传入下一次模型调用。"""

    captured_initial_messages: list[list[dict[str, Any]]] = []
    _install_minimal_agent_loop_fakes(
        monkeypatch,
        [
            _Response([_TextBlock("第一轮已读取 hello.py。")]),
            _Response([_TextBlock("第二轮基于上一轮继续回答。")]),
        ],
        captured_initial_messages=captured_initial_messages,
    )
    session = AgentSession(goal_controller=GoalController(evaluator=object()))

    first_answer = agent_loop.run_agent("请读取 hello.py", session=session)
    second_answer = agent_loop.run_agent("基于刚才结果继续解释", session=session)

    assert first_answer == "第一轮已读取 hello.py。"
    assert second_answer == "第二轮基于上一轮继续回答。"
    assert captured_initial_messages[0] == [
        {"role": "user", "content": "请读取 hello.py"},
    ]
    assert captured_initial_messages[1] == [
        {"role": "user", "content": "请读取 hello.py"},
        {
            "role": "assistant",
            "content": [_TextBlock("第一轮已读取 hello.py。")],
        },
        {"role": "user", "content": "基于刚才结果继续解释"},
    ]


def test_repeated_schema_failures_enter_finalization_without_tool_loop(
    monkeypatch: Any,
) -> None:
    """模型连续遗漏必填参数时，Harness 不能一直重试到工具轮次上限。"""

    _install_minimal_agent_loop_fakes(
        monkeypatch,
        [
            _Response([_ToolUseBlock("call_1", "write_file", {})]),
            _Response([_ToolUseBlock("call_2", "write_file", {})]),
        ],
    )
    attempted_calls: list[tuple[str, dict[str, Any]]] = []

    def fake_execute_tool_with_hooks(**kwargs: Any) -> tuple[str, bool]:
        attempted_calls.append((kwargs["tool_name"], kwargs["tool_input"]))
        return "工具参数校验失败：write_file 缺少必填参数：path、content", True

    monkeypatch.setattr(
        agent_loop,
        "execute_tool_with_hooks",
        fake_execute_tool_with_hooks,
    )
    monkeypatch.setattr(
        agent_loop,
        "generate_finalization_answer",
        lambda **_: "工具参数连续无效，Harness 已停止重试。",
    )

    answer = agent_loop.run_agent("请创建说明文档")

    assert answer == "工具参数连续无效，Harness 已停止重试。"
    assert attempted_calls == [("write_file", {}), ("write_file", {})]
