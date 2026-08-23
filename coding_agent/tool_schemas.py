"""暴露给模型的工具 JSON Schema。"""

from typing import Any

from coding_agent.command_tools import (
    ALLOWED_PROGRAMS,
    DEFAULT_COMMAND_TIMEOUT_SECONDS,
    MAX_COMMAND_ARGUMENT_CHARS,
    MAX_COMMAND_ARGUMENTS,
    MAX_COMMAND_TIMEOUT_SECONDS,
)
from coding_agent.planning import MAX_PLAN_ITEM_CHARS, MAX_PLAN_ITEMS
from coding_agent.workspace_tools import (
    MAX_EDIT_TEXT_CHARS,
    MAX_GLOB_PATTERN_CHARS,
    MAX_READ_LINES,
)

TOOLS: list[dict[str, Any]] = [
    {
        "name": "list_files",
        "description": "列出 Coding Agent 当前工作区中的文件和目录。",
        "input_schema": {
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "相对于工作区根目录的目录路径，默认为当前目录。",
                    "default": ".",
                }
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "read_file",
        "description": (
            "读取工作区中的 UTF-8 文本文件，并返回带行号的内容。"
            "在解释文件内容前应先调用此工具，不能凭文件名猜测代码。"
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "相对于工作区根目录的文件路径。",
                },
                "start_line": {
                    "type": "integer",
                    "description": "开始读取的行号，从 1 开始，默认为 1。",
                    "minimum": 1,
                    "default": 1,
                },
                "max_lines": {
                    "type": "integer",
                    "description": "本次最多读取的行数，默认为 200。",
                    "minimum": 1,
                    "maximum": MAX_READ_LINES,
                    "default": MAX_READ_LINES,
                },
            },
            "required": ["path"],
            "additionalProperties": False,
        },
    },
    {
        "name": "search_text",
        "description": (
            "在工作区文本文件中搜索指定文本，返回文件路径、行号和匹配内容。"
            "适合在不知道代码位于哪个文件时先定位文件。"
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "需要搜索的文本，不支持正则表达式。",
                    "minLength": 1,
                },
                "path": {
                    "type": "string",
                    "description": "搜索起点，可以是文件或目录，默认为当前工作区。",
                    "default": ".",
                },
            },
            "required": ["query"],
            "additionalProperties": False,
        },
    },
    {
        "name": "write_file",
        "description": (
            "在工作区中创建或覆盖一个 UTF-8 文本文件。这是有副作用的操作，执行前需要用户批准。"
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "相对于工作区根目录的文件路径。",
                },
                "content": {
                    "type": "string",
                    "description": "需要写入文件的完整文本内容。",
                },
            },
            "required": ["path", "content"],
            "additionalProperties": False,
        },
    },
    {
        "name": "edit_file",
        "description": (
            "通过唯一的旧文本片段，对工作区中的已有 UTF-8 文本文件"
            "进行一次精确替换。"
            "修改已有文件的局部内容时优先使用此工具，"
            "不要为了修改几行代码而整体覆盖文件。"
            "这是有副作用的操作，执行前需要用户批准。"
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "相对于工作区根目录的已有文件路径。",
                },
                "old_text": {
                    "type": "string",
                    "description": (
                        "文件中当前真实存在、且只出现一次的完整旧文本片段。必须保留原始缩进和换行。"
                    ),
                    "minLength": 1,
                    "maxLength": MAX_EDIT_TEXT_CHARS,
                },
                "new_text": {
                    "type": "string",
                    "description": (
                        "用于替换 old_text 的新文本。允许为空字符串，表示精确删除 old_text。"
                    ),
                    "maxLength": MAX_EDIT_TEXT_CHARS,
                },
            },
            "required": [
                "path",
                "old_text",
                "new_text",
            ],
            "additionalProperties": False,
        },
    },
    {
        "name": "run_command",
        "description": (
            "在固定工作区中执行受限程序。"
            "当前只允许 python、pytest 和 ruff。"
            "参数规则："
            "python 的第一个参数必须是工作区内的 .py 文件，"
            "禁止使用 -c、-m；"
            "pytest 可以接收测试文件路径以及 -q、-v 等测试参数；"
            "ruff 的第一个参数必须是 check，"
            "例如 ['check', 'calculator.py', 'test_calculator.py']。"
            "不支持 Shell 字符串、管道、重定向或任意程序。"
            "执行前需要用户批准。"
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "program": {
                    "type": "string",
                    "description": "需要执行的受限程序名称。",
                    "enum": sorted(ALLOWED_PROGRAMS),
                },
                "arguments": {
                    "type": "array",
                    "description": (
                        "传递给程序的参数列表，每个参数必须独立提供。"
                        "python 示例：['script.py']；"
                        "pytest 示例：['-q', 'test_calculator.py']；"
                        "ruff 示例：['check', 'calculator.py', 'test_calculator.py']。"
                        "不能拼成 Shell 命令字符串。"
                    ),
                    "maxItems": MAX_COMMAND_ARGUMENTS,
                    "items": {
                        "type": "string",
                        "maxLength": MAX_COMMAND_ARGUMENT_CHARS,
                    },
                    "default": [],
                },
                "timeout_seconds": {
                    "type": "integer",
                    "description": "命令最大执行秒数。",
                    "minimum": 1,
                    "maximum": MAX_COMMAND_TIMEOUT_SECONDS,
                    "default": DEFAULT_COMMAND_TIMEOUT_SECONDS,
                },
            },
            "required": ["program"],
            "additionalProperties": False,
        },
    },
    {
        "name": "update_plan",
        "description": (
            "创建或更新复杂任务的结构化执行计划。"
            "计划最多八项，同一时间最多一个任务处于 in_progress。"
            "简单的一步任务不需要创建计划。"
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "items": {
                    "type": "array",
                    "description": "当前完整计划，而不是局部增量。",
                    "minItems": 1,
                    "maxItems": MAX_PLAN_ITEMS,
                    "items": {
                        "type": "object",
                        "properties": {
                            "id": {
                                "type": "string",
                                "description": "稳定且唯一的任务项 ID。",
                                "minLength": 1,
                                "maxLength": 50,
                            },
                            "content": {
                                "type": "string",
                                "description": "清晰、可验证的任务步骤。",
                                "minLength": 1,
                                "maxLength": MAX_PLAN_ITEM_CHARS,
                            },
                            "status": {
                                "type": "string",
                                "enum": ["pending", "in_progress", "completed"],
                            },
                        },
                        "required": ["id", "content", "status"],
                        "additionalProperties": False,
                    },
                }
            },
            "required": ["items"],
            "additionalProperties": False,
        },
    },
    {
        "name": "delegate_to_explorer",
        "description": (
            "把一个边界明确的只读代码调查任务委派给 Explorer 子 Agent。"
            "适合跨文件定位、查找定义、梳理调用关系或收集代码证据。"
            "不适合写文件、执行命令或只需读取一个已知文件的简单任务。"
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "task": {
                    "type": "string",
                    "description": (
                        "交给 Explorer 的完整调查任务，必须说明调查目标、范围和预期输出。"
                    ),
                    "minLength": 10,
                    "maxLength": 1000,
                }
            },
            "required": ["task"],
            "additionalProperties": False,
        },
    },
    {
        "name": "glob_files",
        "description": (
            "按文件路径模式查找工作区中的文件。"
            "适合查找某类文件，例如 **/*.py、**/test_*.py 或 *.md。"
            "该工具匹配文件路径和文件名，不搜索文件正文。"
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "pattern": {
                    "type": "string",
                    "description": (
                        "相对 Glob 模式，例如 **/*.py、**/test_*.py 或 pyproject.toml。"
                    ),
                    "minLength": 1,
                    "maxLength": MAX_GLOB_PATTERN_CHARS,
                },
                "path": {
                    "type": "string",
                    "description": "开始查找的相对工作区目录，默认为当前工作区。",
                    "default": ".",
                },
            },
            "required": ["pattern"],
            "additionalProperties": False,
        },
    },
    {
        "name": "load_skill",
        "description": (
            "按名称加载一个 Skill 的完整 SKILL.md。"
            "系统提示词只提供 Skill 名称和描述；"
            "当任务与某个 Skill 匹配时，应先使用本工具加载完整说明，"
            "然后再按照 Skill 指导执行任务。"
            "不得猜测尚未加载的 Skill 正文。"
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "name": {
                    "type": "string",
                    "description": (
                        "需要加载的 Skill 名称，必须来自系统提示词中的可用 Skill 目录。"
                    ),
                    "minLength": 1,
                    "maxLength": 100,
                    "pattern": ("^[a-z0-9]+(?:-[a-z0-9]+)*$"),
                }
            },
            "required": ["name"],
            "additionalProperties": False,
        },
    },
]
