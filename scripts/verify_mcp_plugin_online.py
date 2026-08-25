"""使用真实模型验收 S14 MCP Plugin 链路。

本脚本只连接教学用的内存 ``docs`` Server，不访问外部 MCP 服务，也不会修改工作区。
它重点验证：模型先连接 Server，下一轮看到命名空间工具，并通过现有权限与执行 Hook 完成调用。
"""

from __future__ import annotations

import io
import json
import sys
from contextlib import redirect_stdout
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from coding_agent.agent_loop import run_agent

ONLINE_PROMPT = """
请完成一次 S14 MCP Plugin 在线验收，严格按以下步骤执行：
1. 首先调用 connect_mcp，参数 name 必须是 docs；
2. 连接成功后，在后续轮次调用 mcp__docs__search，query 使用 "agent hooks"；
3. 再调用 mcp__docs__get_version；
4. 不要连接 deploy，也不要调用任何文件、命令或团队工具；
5. 最终回答必须明确写出 docs 搜索结果、API 版本，以及两个命名空间工具的完整名称。
""".strip()


def main() -> None:
    """运行真实模型并检查完整 MCP 链路证据。"""

    # Windows PyCharm/PowerShell 可能仍使用 GBK；验收输出包含中文和符号，
    # 统一使用 UTF-8，避免模型结果已成功但脚本打印阶段失败。
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    output_buffer = io.StringIO()

    with redirect_stdout(output_buffer):
        answer = run_agent(ONLINE_PROMPT)

    trace = output_buffer.getvalue()
    print(trace, end="")
    print("\n===== S14 MCP Online Result =====")
    print(answer)

    # 不能只判断工具名称是否出现在日志中：模型可能仅在文字里提到名称，
    # 或工具已经发起但实际执行失败。这里解析结构化 Hook，验证真实完成事件。
    hook_events = [
        json.loads(line.removeprefix("[Hook] "))
        for raw_line in trace.splitlines()
        if (line := raw_line.strip()).startswith("[Hook] ")
    ]

    tool_finished_events = {
        event["tool_name"]: event
        for event in hook_events
        if event.get("event") == "tool_finished"
    }

    required_tools = (
        "connect_mcp",
        "mcp__docs__search",
        "mcp__docs__get_version",
    )

    missing_tools = [
        tool_name
        for tool_name in required_tools
        if tool_name not in tool_finished_events
    ]
    if missing_tools:
        raise RuntimeError(
            "S14 MCP 在线验收缺少真实 tool_finished 事件："
            + "、".join(missing_tools)
        )

    failed_tools = [
        tool_name
        for tool_name in required_tools
        if tool_finished_events[tool_name].get("is_error") is not False
    ]
    if failed_tools:
        raise RuntimeError(
            "S14 MCP 在线验收存在失败工具："
            + "、".join(failed_tools)
        )

    # MCP 工具是在连接后动态发现的，因此不允许与 connect_mcp 同轮执行。
    connect_round = tool_finished_events["connect_mcp"]["agent_round"]
    dynamic_tool_names = (
        "mcp__docs__search",
        "mcp__docs__get_version",
    )
    invalid_round_tools = [
        tool_name
        for tool_name in dynamic_tool_names
        if tool_finished_events[tool_name]["agent_round"] <= connect_round
    ]
    if invalid_round_tools:
        raise RuntimeError(
            "动态 MCP 工具必须在 connect_mcp 后续轮次执行："
            + "、".join(invalid_round_tools)
        )

    # Hook 只能证明调用完成，还要确认真实结果确实回到了 Agent 上下文。
    required_tool_results = {
        "Connected to MCP server 'docs'": "docs Server 连接结果",
        "[docs] 找到 3 条与 'agent hooks' 相关的文档": "docs 搜索结果",
        "[docs] API v2.1.0": "docs API 版本结果",
    }
    missing_results = [
        description
        for evidence, description in required_tool_results.items()
        if evidence not in trace
    ]
    if missing_results:
        raise RuntimeError(
            "S14 MCP 在线验收缺少真实工具结果："
            + "、".join(missing_results)
        )

    print("\n[PASS] S14 MCP Plugin 在线链路验收通过")
    print("本次验收仅使用内存 MCP Server，未访问外部 MCP 服务")


if __name__ == "__main__":
    main()
