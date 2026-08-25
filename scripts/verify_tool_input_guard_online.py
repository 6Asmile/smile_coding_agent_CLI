"""用真实模型验证工具参数校验、审批与写入的完整边界。

脚本使用临时工作区和临时 Harness 状态目录，不会修改 workspaces/s01。
它会为这一次受控在线验收自动批准写入，但会核验审批收到的 path/content
不是空对象，从而覆盖兼容模型 API 可能输出畸形 Tool Use 的真实风险。
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from coding_agent import agent_loop, workspace_tools


def main() -> None:
    """在隔离目录中完成一次真实模型的受控写入验收。"""

    approvals: list[tuple[str, dict[str, Any], str]] = []

    def approve_for_smoke_test(
        tool_name: str,
        tool_input: dict[str, Any],
        reason: str,
    ) -> bool:
        """仅供临时在线验证使用，记录完整参数后批准。"""

        approvals.append((tool_name, dict(tool_input), reason))
        return True

    original_workspace_root = workspace_tools.WORKSPACE_ROOT
    original_memory_root = agent_loop.DEFAULT_MEMORY_ROOT
    original_task_root = agent_loop.DEFAULT_TASK_ROOT
    original_cron_root = agent_loop.DEFAULT_CRON_ROOT
    original_approval_callback = agent_loop.request_user_approval

    try:
        with tempfile.TemporaryDirectory(
            prefix="coding-agent-tool-input-online-"
        ) as temp_directory:
            temp_root = Path(temp_directory)
            workspace_tools.WORKSPACE_ROOT = temp_root
            agent_loop.DEFAULT_MEMORY_ROOT = temp_root / ".memory"
            agent_loop.DEFAULT_TASK_ROOT = temp_root / ".tasks"
            agent_loop.DEFAULT_CRON_ROOT = temp_root / ".cron"
            agent_loop.request_user_approval = approve_for_smoke_test

            answer = agent_loop.run_agent(
                "在当前工作区创建 online_write_smoke.md，文件内容必须严格为 "
                "online-tool-input-validation-passed。不要读取、列出、搜索文件，"
                "不要加载 Skill，不要创建计划；请直接且只调用一次 write_file。"
            )

            output_file = temp_root / "online_write_smoke.md"
            if not output_file.is_file():
                raise AssertionError("真实模型没有成功创建 smoke 文件")
            if output_file.read_text(encoding="utf-8") != "online-tool-input-validation-passed":
                raise AssertionError("smoke 文件内容与用户要求不一致")
    finally:
        workspace_tools.WORKSPACE_ROOT = original_workspace_root
        agent_loop.DEFAULT_MEMORY_ROOT = original_memory_root
        agent_loop.DEFAULT_TASK_ROOT = original_task_root
        agent_loop.DEFAULT_CRON_ROOT = original_cron_root
        agent_loop.request_user_approval = original_approval_callback

    if len(approvals) != 1:
        raise AssertionError(f"期望一次写入审批，实际得到 {len(approvals)} 次")

    tool_name, tool_input, reason = approvals[0]
    if tool_name != "write_file":
        raise AssertionError(f"审批工具不正确：{tool_name}")
    if tool_input.get("path") != "online_write_smoke.md":
        raise AssertionError(f"审批参数 path 不正确：{tool_input.get('path')!r}")
    if tool_input.get("content") != "online-tool-input-validation-passed":
        raise AssertionError("审批参数 content 不正确或为空")
    if "online_write_smoke.md" not in reason:
        raise AssertionError("审批原因没有展示实际写入路径")

    print("\n===== Tool Input Guard 在线验收 =====")
    print("[PASS] 真实模型只触发一次 write_file 审批")
    print("[PASS] 审批参数包含正确的 path 和 content")
    print("[PASS] 临时工作区中的文件已按要求真实写入")
    print("[PASS] 工具参数与权限边界在线验证完成")
    print("临时工作区和 Harness 状态目录将在脚本结束后自动删除")
    print("\n模型最终回答：")
    print(answer)


if __name__ == "__main__":
    main()
