"""Agent Harness 的 Cron 默认依赖装配测试。"""

from __future__ import annotations

from pathlib import Path

import pytest

from coding_agent import agent_loop
from coding_agent.cron.tools import CronToolAdapter


def test_default_factory_builds_lazy_adapter(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """工厂组装共享依赖，但在创建任务前不产生目录。"""

    root = tmp_path / ".cron"
    monkeypatch.setattr(
        agent_loop,
        "DEFAULT_CRON_ROOT",
        root,
    )

    adapter = (
        agent_loop.create_default_cron_tool_adapter()
    )

    assert isinstance(adapter, CronToolAdapter)
    assert adapter.scheduler.durable_store.root == root.resolve()
    assert not root.exists()


def test_system_prompt_contains_unique_cron_rules() -> None:
    """Cron 规则接续旧编号，避免重复编号降低维护性。"""

    prompt = agent_loop.BASE_SYSTEM_PROMPT

    for number in range(53, 64):
        assert prompt.count(f"{number}.") == 1

    assert "schedule_cron" in prompt
    assert "list_crons" in prompt
    assert "cancel_cron" in prompt
    assert "durable=true" in prompt
    assert "<scheduled_task>" in prompt
    assert "Scheduled Turn 无人值守" in prompt


def test_system_prompt_requires_real_tool_call_for_approval() -> None:
    """模型不能只用自然语言索要批准后结束当前 Agent Run。"""

    prompt = agent_loop.BASE_SYSTEM_PROMPT

    assert "74." in prompt
    assert "75." in prompt
    assert "必须发出真实工具调用" in prompt
    assert "同一轮展示审批" in prompt


def test_system_prompt_explains_workspace_root_and_invalid_tool_recovery() -> None:
    """模型必须区分 list_files 默认路径与 write_file 的必填参数。"""

    prompt = agent_loop.BASE_SYSTEM_PROMPT

    assert "76." in prompt
    assert "77." in prompt
    assert "78." in prompt
    assert "工作区根目录由 Harness 根据 CLI 启动目录自动定位" in prompt
    assert 'path="."' in prompt
    assert "工具参数校验失败" in prompt
