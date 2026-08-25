"""S17 Goal evaluator 的真实模型最小在线验收。

这不是完整 Agent 任务，而是验证独立、无工具 evaluator 能只依据给定证据
判断一个已经明确满足的完成条件。不会读写工作区，不会创建长期 Memory。
"""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from coding_agent.config import get_settings
from coding_agent.goals import AnthropicGoalEvaluator, GoalController, GoalDecisionAction
from coding_agent.model_client import create_model_client


async def main() -> None:
    settings = get_settings()
    controller = GoalController(
        evaluator=AnthropicGoalEvaluator(
            client=create_model_client(),
            model_id=settings.model_id,
        )
    )
    controller.set_goal("最终回答明确说明 hello() 返回 Hello, Coding Agent!")

    decision = await controller.evaluate_after_turn(
        messages=[
            {"role": "user", "content": "请读取 hello.py 并说明返回值。"},
            {
                "role": "assistant",
                "content": "我已读取真实文件：hello() 返回 Hello, Coding Agent!。",
            },
        ]
    )

    print("===== S17 Goal Loop Online Result =====")
    print(f"action: {decision.action.value}")
    print(f"reason: {decision.reason}")
    print(f"evaluation_count: {decision.evaluation_count}")
    if decision.action is not GoalDecisionAction.ACHIEVED:
        raise RuntimeError("独立 Goal evaluator 未确认已有的明确完成证据")
    if controller.status().active:
        raise RuntimeError("Goal achieved 后仍保持 active")

    print("\n[PASS] S17 Goal evaluator 真实模型在线验收通过")


if __name__ == "__main__":
    asyncio.run(main())
