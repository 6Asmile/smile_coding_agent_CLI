"""
使用真实模型在线验证 Memory Consolidation。

注意：
1. 本脚本会消耗一次真实模型调用；
2. 使用临时 Memory Store，不会污染项目根目录的 .memory；
3. 需要从项目根目录加载有效 .env。
"""

import sys
import tempfile
from pathlib import Path
from uuid import NAMESPACE_URL, uuid5

PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from coding_agent.config import get_settings
from coding_agent.memory.consolidation_pipeline import (
    consolidate_memories_if_needed,
)
from coding_agent.memory.file_store import FileMemoryStore
from coding_agent.memory.models import MemoryRecord
from coding_agent.model_client import (
    create_memory_consolidator,
    create_model_client,
)


def test_records() -> tuple[MemoryRecord, ...]:
    """构造十条包含一组明显重复项的测试 Memory。"""

    contents = (
        (
            "python-test-framework",
            "项目使用 pytest 运行 Python 测试",
            "本项目的 Python 测试框架是 pytest。",
        ),
        (
            "python-test-command",
            "修改 Python 代码后的测试约定",
            "修改 Python 代码后，先运行相关 pytest 测试。",
        ),
        (
            "comment-language",
            "项目教学注释语言约定",
            "教学代码中的关键注释优先使用中文。",
        ),
        (
            "package-manager",
            "项目 Python 依赖管理工具",
            "本项目使用 uv 管理 Python 依赖。",
        ),
        (
            "ide",
            "项目主要开发工具",
            "本项目主要使用 PyCharm 进行开发和运行。",
        ),
        (
            "workspace-boundary",
            "Coding Agent 文件访问边界",
            "Coding Agent 只能访问配置的工作区目录。",
        ),
        (
            "write-approval",
            "文件写入审批约定",
            "修改工作区文件前需要经过人工审批。",
        ),
        (
            "explorer-role",
            "Explorer Agent 的职责",
            "Explorer Agent 只负责只读代码调查，不修改文件。",
        ),
        (
            "context-compaction",
            "上下文压缩目标",
            "上下文压缩必须保留当前目标、约束、计划和关键证据。",
        ),
        (
            "memory-safety",
            "长期记忆安全规则",
            "API Key、密码和访问令牌不能写入长期 Memory。",
        ),
    )

    return tuple(
        MemoryRecord(
            record_id=str(uuid5(NAMESPACE_URL, f"online-{index}")),
            name=name,
            description=description,
            memory_type="project",
            body=body,
        )
        for index, (name, description, body) in enumerate(contents)
    )


def main() -> None:
    """执行一次真实模型 Consolidation 并展示最终记录。"""

    settings = get_settings()
    client = create_model_client()
    consolidator = create_memory_consolidator(
        client=client,
        model_id=settings.model_id,
    )

    with tempfile.TemporaryDirectory(
        prefix="coding-agent-consolidation-online-"
    ) as temp_directory:
        store = FileMemoryStore(Path(temp_directory))

        for record in test_records():
            store.create(record)

        store.rebuild_index()

        result = consolidate_memories_if_needed(
            store,
            consolidator=consolidator,
        )

        print("\n===== Online Consolidation Result =====")
        print(f"status: {result.status}")
        print(f"input_record_count: {result.input_record_count}")
        print(f"output_record_count: {result.output_record_count}")
        print(f"merged_record_count: {result.merged_record_count}")
        print(f"updated_record_count: {result.updated_record_count}")

        if result.failure_reason:
            print(f"failure_reason: {result.failure_reason}")

        if result.status not in {
            "completed",
            "completed_no_changes",
        }:
            raise RuntimeError(
                "在线 Consolidation 未完成，请根据 status 和 reason 排查"
            )

        persisted_records = tuple(store.list_records())

        if len(store.read_index()) != len(persisted_records):
            raise AssertionError("在线整理后 Memory Index 与正文数量不一致")

        print("\n===== Persisted Records =====")

        for record in persisted_records:
            print(
                f"- id={record.record_id} "
                f"revision={record.revision} "
                f"type={record.memory_type} "
                f"name={record.name}"
            )
            print(f"  description={record.description}")
            print(f"  body={record.body}")

        print("\n[PASS] 真实模型 Consolidation 在线验证完成")
        print("临时 Store 将在脚本结束后自动删除")


if __name__ == "__main__":
    main()
