"""在线验证只读 Explorer 子 Agent。"""

from coding_agent.subagents import (
    EXPLORER_TOOLS,
    run_explorer_subagent,
)


def main() -> None:
    """验证工具边界和实际代码调查能力。"""

    tool_names = {
        tool["name"]
        for tool in EXPLORER_TOOLS
    }

    expected_tool_names = {
        "list_files",
        "glob_files",
        "read_file",
        "search_text",
    }

    assert tool_names == expected_tool_names
    assert "write_file" not in tool_names
    assert "update_plan" not in tool_names

    print("[PASS] Explorer 只暴露四个只读工具")

    report = run_explorer_subagent(
        task=(
            "请找到定义 hello 函数的文件，"
            "读取真实代码，并报告："
            "文件路径、函数用途和返回值。"
            "不要修改任何文件。"
        )
    )

    print("\n===== Explorer 最终调查报告 =====")
    print(report)


if __name__ == "__main__":
    main()
