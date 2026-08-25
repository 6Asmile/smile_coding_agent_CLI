"""S17 Goal Loop 与真实主 Agent Loop 的端到端在线验收。

任务只读 `workspaces/s01/hello.py`，不会请求写入审批或修改工作区。
该脚本会调用主模型与一次独立 Goal evaluator。
"""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from coding_agent.agent_loop import create_default_agent_session, run_agent


def main() -> None:
    session = create_default_agent_session()
    session.goal_controller.set_goal(
        "读取工作区 hello.py，并在最终回答中明确说明 hello() 返回 Hello, Coding Agent!"
    )
    answer = run_agent(
        "请完成当前 active Goal。仅可读取工作区文件，不要修改任何文件。",
        session=session,
    )

    print("===== S17 Goal Loop Agent Online Result =====")
    print(answer)
    if "Hello, Coding Agent!" not in answer:
        raise RuntimeError("主 Agent 最终答案没有给出目标要求的返回值")
    if session.goal_controller.status().active:
        raise RuntimeError("Goal 没有被独立 evaluator 确认 achieved")

    print("\n[PASS] S17 Goal Loop 主循环在线验收通过")


if __name__ == "__main__":
    main()
