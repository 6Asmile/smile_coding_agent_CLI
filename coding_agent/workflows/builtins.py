"""宿主内置、模型只能按名称选择的可信 Workflow。"""

from __future__ import annotations

import json
from typing import Any

from coding_agent.workflows.models import (
    WorkflowDefinition,
    WorkflowMetadata,
)
from coding_agent.workflows.registry import WorkflowRegistry
from coding_agent.workflows.runtime import WorkflowExecutionContext

FINDING_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "findings": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "severity": {
                        "type": "string",
                        "enum": ["high", "medium", "low"],
                    },
                    "title": {"type": "string"},
                    "evidence": {"type": "string"},
                    "recommendation": {"type": "string"},
                },
                "required": [
                    "severity",
                    "title",
                    "evidence",
                    "recommendation",
                ],
                "additionalProperties": False,
            },
        }
    },
    "required": ["findings"],
    "additionalProperties": False,
}

REVIEW_OUTPUT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "summary": {"type": "string"},
        "findings": FINDING_SCHEMA["properties"]["findings"],
        "verification_notes": {
            "type": "array",
            "items": {"type": "string"},
        },
    },
    "required": ["summary", "findings", "verification_notes"],
    "additionalProperties": False,
}


async def review_changes_workflow(
    context: WorkflowExecutionContext,
    args: dict[str, Any],
) -> dict[str, Any]:
    """对调用方显式提供的变更材料执行并行初审和交叉核验。"""

    material = args["material"]
    focuses = args.get("focuses") or ["correctness", "security"]

    context.phase("并行初审")

    def make_scan(focus: str, index: int):
        async def scan() -> Any:
            return await context.agent(
                (
                    f"请从 {focus} 维度审查以下变更材料。"
                    "只报告能由材料直接支持的问题；没有问题时返回空 findings。\n\n"
                    f"<change-material>\n{material}\n</change-material>"
                ),
                step_id=f"scan-{index}",
                label=f"{focus} 初审",
                schema=FINDING_SCHEMA,
            )

        return scan

    scan_results = await context.parallel(
        [make_scan(focus, index) for index, focus in enumerate(focuses)]
    )

    context.phase("交叉核验")
    combined_findings = [
        finding for result in scan_results for finding in result.get("findings", [])
    ]
    final_result = await context.agent(
        (
            "请核验、去重并按 high、medium、low 排序以下代码审查候选。"
            "不得添加候选材料没有支持的新事实；证据不足的候选应删除。\n\n"
            + json.dumps(combined_findings, ensure_ascii=False)
        ),
        step_id="verify-and-summarize",
        label="交叉核验与汇总",
        schema=REVIEW_OUTPUT_SCHEMA,
    )
    return final_result


def create_default_workflow_registry() -> WorkflowRegistry:
    """创建默认可信 Registry；这里不接受模型上传 Python 代码。"""

    registry = WorkflowRegistry()
    registry.register(
        WorkflowDefinition(
            metadata=WorkflowMetadata(
                name="review-changes",
                version="1",
                description=("对调用方提供的代码变更材料执行多维初审、交叉核验和结构化汇总"),
                phases=("并行初审", "交叉核验"),
                input_schema={
                    "type": "object",
                    "properties": {
                        "material": {
                            "type": "string",
                            "minLength": 1,
                            "maxLength": 20_000,
                        },
                        "focuses": {
                            "type": "array",
                            "items": {"type": "string", "minLength": 1},
                            "minItems": 1,
                            "maxItems": 4,
                        },
                    },
                    "required": ["material"],
                    "additionalProperties": False,
                },
                output_schema=REVIEW_OUTPUT_SCHEMA,
            ),
            script=review_changes_workflow,
        )
    )
    return registry
