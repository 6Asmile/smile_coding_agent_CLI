"""S16 Workflow Runtime 的真实模型最小在线验收。

该脚本会消耗少量模型额度，但使用临时 Workflow Store，
不会污染项目的 .workflows 状态目录。
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from coding_agent.config import get_settings
from coding_agent.model_client import create_model_client
from coding_agent.workflows import create_default_workflow_service


def main() -> None:
    settings = get_settings()
    with tempfile.TemporaryDirectory(prefix="coding-agent-workflow-online-") as directory:
        service = create_default_workflow_service(
            client=create_model_client(),
            model_id=settings.model_id,
            root=Path(directory),
        )
        rendered, is_error = service.call(
            {
                "name": "review-changes",
                "args": {
                    "material": ("def hello() -> str:\n    return 'Hello, Coding Agent!'\n"),
                    "focuses": ["correctness"],
                },
            }
        )

    print("===== S16 Workflow Online Result =====")
    print(rendered)
    if is_error:
        raise RuntimeError("review-changes Workflow 返回 failed 状态")
    if '"status": "completed"' not in rendered:
        raise RuntimeError("Workflow 没有进入 completed 状态")
    if '"summary"' not in rendered or '"verification_notes"' not in rendered:
        raise RuntimeError("Workflow 输出缺少受约束的结构化字段")

    print("\n[PASS] S16 Workflow 真实模型在线验收通过")


if __name__ == "__main__":
    main()
