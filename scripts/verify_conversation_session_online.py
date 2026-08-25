"""使用真实模型验证 CLI 进程内连续对话 Session。

本脚本验证的不是模型口头声称“记得上一轮”，而是第二轮实际发送给模型的
messages 是否包含第一轮的完整消息轨迹。脚本使用临时 Harness 状态目录，
不会污染项目的 .memory、.tasks 和 .cron。

运行方式：
    uv run python scripts/verify_conversation_session_online.py
"""

from __future__ import annotations

import sys
import tempfile
from copy import deepcopy
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from coding_agent import agent_loop


def message_texts(messages: list[dict[str, Any]], role: str) -> list[str]:
    """提取指定角色的纯文本消息，供稳定断言使用。"""

    return [
        content
        for message in messages
        if message.get("role") == role
        and isinstance((content := message.get("content")), str)
    ]


def main() -> None:
    """连续执行两轮真实 Agent，并检查第二轮请求的上下文。"""

    observed_model_requests: list[list[dict[str, Any]]] = []
    original_request = agent_loop.request_tool_enabled_response

    def capture_request(**kwargs: Any) -> Any:
        """保留调用前的模型消息快照，不改变真实请求。"""

        observed_model_requests.append(deepcopy(kwargs["messages"]))
        return original_request(**kwargs)

    # Online 验收不应向学习项目的长期状态目录写入测试数据。
    original_memory_root = agent_loop.DEFAULT_MEMORY_ROOT
    original_task_root = agent_loop.DEFAULT_TASK_ROOT
    original_cron_root = agent_loop.DEFAULT_CRON_ROOT
    agent_loop.request_tool_enabled_response = capture_request

    try:
        with tempfile.TemporaryDirectory(
            prefix="coding-agent-session-online-"
        ) as temp_directory:
            temp_root = Path(temp_directory)
            agent_loop.DEFAULT_MEMORY_ROOT = temp_root / ".memory"
            agent_loop.DEFAULT_TASK_ROOT = temp_root / ".tasks"
            agent_loop.DEFAULT_CRON_ROOT = temp_root / ".cron"

            # 由同一个 Session 串联两次 run_agent()，与 CLI 正常多轮输入
            # 使用的是同一条核心路径。
            session = agent_loop.create_default_agent_session()
            first_prompt = (
                "请使用 read_file 读取 hello.py，并告诉我 hello() 的返回值。"
                "完成后直接结束。"
            )
            first_answer = agent_loop.run_agent(first_prompt, session=session)
            second_request_start = len(observed_model_requests)

            second_prompt = (
                "这是同一 Session 的第二轮。不要调用任何工具，也不要重新读取文件。"
                "只依据上一轮已经得到的真实观察，回答 hello() 的返回值和来源文件。"
            )
            second_answer = agent_loop.run_agent(second_prompt, session=session)
    finally:
        agent_loop.request_tool_enabled_response = original_request
        agent_loop.DEFAULT_MEMORY_ROOT = original_memory_root
        agent_loop.DEFAULT_TASK_ROOT = original_task_root
        agent_loop.DEFAULT_CRON_ROOT = original_cron_root

    if len(observed_model_requests) <= second_request_start:
        raise AssertionError("第二轮没有真正发起模型请求")

    # 第二轮第一次请求就是检验点：它必须已经携带第一轮的对话轨迹，
    # 而不是只包含当前用户问题。
    second_turn_messages = observed_model_requests[second_request_start]
    previous_user_messages = message_texts(second_turn_messages[:-1], "user")

    if first_prompt not in previous_user_messages:
        raise AssertionError("第二轮模型请求中缺少第一轮用户消息")
    if not any(message.get("role") == "assistant" for message in second_turn_messages[:-1]):
        raise AssertionError("第二轮模型请求中缺少第一轮 Assistant 消息")
    if second_turn_messages[-1] != {"role": "user", "content": second_prompt}:
        raise AssertionError("第二轮当前用户消息不在上下文末尾")

    print("\n===== 连续对话 Session 在线验收 =====")
    print(f"第一轮模型调用次数：{second_request_start}")
    print(f"第二轮首个请求消息数：{len(second_turn_messages)}")
    print("[PASS] 第二轮真实模型请求已包含第一轮用户与 Assistant 消息")
    print("\n第一轮最终回答：")
    print(first_answer)
    print("\n第二轮最终回答：")
    print(second_answer)
    print("\n[PASS] 连续对话 Session 在线验证完成")
    print("临时 Harness 状态目录将在脚本结束后自动删除")


if __name__ == "__main__":
    main()
