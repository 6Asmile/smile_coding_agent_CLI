"""暴露给模型的工具 JSON Schema。"""

from typing import Any

from coding_agent.command_tools import (
    ALLOWED_PROGRAMS,
    DEFAULT_COMMAND_TIMEOUT_SECONDS,
    MAX_COMMAND_ARGUMENT_CHARS,
    MAX_COMMAND_ARGUMENTS,
    MAX_COMMAND_TIMEOUT_SECONDS,
)
from coding_agent.cron.expression import (
    MAX_CRON_EXPRESSION_CHARS,
)
from coding_agent.cron.models import (
    MAX_CRON_PROMPT_CHARS,
    MAX_TIMEZONE_CHARS,
)
from coding_agent.planning import MAX_PLAN_ITEM_CHARS, MAX_PLAN_ITEMS
from coding_agent.tasks.models import (
    MAX_TASK_DEPENDENCIES,
    MAX_TASK_DESCRIPTION_CHARS,
    MAX_TASK_SUBJECT_CHARS,
)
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
            "在工作区中创建或覆盖一个 UTF-8 文本文件。"
            "必须同时提供非空 path 和完整 content；path 相对工作区根目录。"
            "这是有副作用的操作，执行前需要用户批准。"
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "相对于工作区根目录的文件路径。",
                    "minLength": 1,
                },
                "content": {
                    "type": "string",
                    "description": "需要写入文件的完整文本内容。",
                    "minLength": 1,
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
            "命令默认同步执行；只有确实需要在命令运行期间"
            "继续处理其他独立工作时，才设置 "
            "run_in_background=true。"
            "后台执行会立即返回 Background Job ID，"
            "完成结果将在后续轮次作为独立通知出现。"
            "无论同步还是后台执行，执行前都需要用户批准。"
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
                "run_in_background": {
                    "type": "boolean",
                    "description": (
                        "是否把命令提交到后台执行。"
                        "默认为 false，表示当前工具调用等待命令完成。"
                        "只有需要在执行命令期间继续调查、读取或处理"
                        "其他独立工作时，才显式设置为 true。"
                        "后台执行不会绕过命令审批和安全校验。"
                    ),
                    "default": False,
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
        "name": "create_task",
        "description": (
            "创建一条可跨会话恢复的持久化任务，并返回运行时生成的任务 ID。"
            "构建依赖图时必须先创建全部任务节点，取得真实 ID 后再调用 update_task。"
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "subject": {
                    "type": "string",
                    "description": "简短、清晰的任务标题。",
                    "minLength": 1,
                    "maxLength": MAX_TASK_SUBJECT_CHARS,
                },
                "description": {
                    "type": "string",
                    "description": "恢复任务时仍然足够执行的完整描述。",
                    "maxLength": MAX_TASK_DESCRIPTION_CHARS,
                    "default": "",
                },
            },
            "required": ["subject"],
            "additionalProperties": False,
        },
    },
    {
        "name": "update_task",
        "description": (
            "使用 create_task 已返回的真实 ID，为 pending 且未认领的持久化任务追加依赖。"
            "禁止猜测任务 ID；自依赖、缺失依赖和循环依赖会被拒绝。"
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "task_id": {
                    "type": "string",
                    "pattern": "^task_[0-9a-f]{8}$",
                },
                "addBlockedBy": {
                    "type": "array",
                    "minItems": 1,
                    "maxItems": MAX_TASK_DEPENDENCIES,
                    "items": {
                        "type": "string",
                        "pattern": "^task_[0-9a-f]{8}$",
                    },
                },
            },
            "required": ["task_id", "addBlockedBy"],
            "additionalProperties": False,
        },
    },
    {
        "name": "list_tasks",
        "description": ("列出持久化任务板中的任务状态、owner、依赖和当前可认领任务。"),
        "input_schema": {
            "type": "object",
            "properties": {},
            "additionalProperties": False,
        },
    },
    {
        "name": "get_task",
        "description": "按任务 ID 读取完整持久化任务记录。",
        "input_schema": {
            "type": "object",
            "properties": {
                "task_id": {
                    "type": "string",
                    "pattern": "^task_[0-9a-f]{8}$",
                }
            },
            "required": ["task_id"],
            "additionalProperties": False,
        },
    },
    {
        "name": "claim_task",
        "description": (
            "认领一条全部前置依赖已经完成的 pending 任务。"
            "owner 由 Harness 根据当前 Agent 身份填写，不能由模型伪造。"
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "task_id": {
                    "type": "string",
                    "pattern": "^task_[0-9a-f]{8}$",
                }
            },
            "required": ["task_id"],
            "additionalProperties": False,
        },
    },
    {
        "name": "complete_task",
        "description": ("完成当前 Agent 已认领的 in_progress 任务，并返回刚刚被解锁的下游任务。"),
        "input_schema": {
            "type": "object",
            "properties": {
                "task_id": {
                    "type": "string",
                    "pattern": "^task_[0-9a-f]{8}$",
                }
            },
            "required": ["task_id"],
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
    {
        "name": "schedule_cron",
        "description": (
            "创建一条未来按照五字段 Cron 表达式触发的任务计划。"
            "该工具只登记未来任务，不会立即执行 prompt。"
            "例如每天 09:00 使用 0 9 * * *，"
            "每 5 分钟使用 */5 * * * *。"
            "如果用户只要求立即完成当前任务，不要调用本工具。"
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "cron": {
                    "type": "string",
                    "description": (
                        "五字段 Cron 表达式，字段顺序为：分钟、小时、日、月、星期。不支持秒字段。"
                    ),
                    "minLength": 9,
                    "maxLength": (MAX_CRON_EXPRESSION_CHARS),
                    # Schema 只检查必须恰好有五个非空字段。
                    #
                    # 字段范围、步长和组合合法性仍由
                    # CronExpression + croniter 统一校验。
                    "pattern": (r"^\S+(?:\s+\S+){4}$"),
                },
                "prompt": {
                    "type": "string",
                    "description": (
                        "计划到期后作为新用户消息"
                        "交给主 Agent 执行的完整任务描述。"
                        "它应该描述实际工作，"
                        "而不是只写“执行一下”。"
                    ),
                    "minLength": 1,
                    "maxLength": (MAX_CRON_PROMPT_CHARS),
                },
                "timezone": {
                    "type": "string",
                    "description": (
                        "用于解释 Cron 表达式的 IANA 时区，例如 Asia/Shanghai、Asia/Tokyo 或 UTC。"
                    ),
                    "minLength": 1,
                    "maxLength": MAX_TIMEZONE_CHARS,
                    "default": "Asia/Shanghai",
                },
                "recurring": {
                    "type": "boolean",
                    "description": (
                        "是否在每次成功投递后继续计算下一次触发时间。false 表示只触发一次。"
                    ),
                    "default": True,
                },
                "durable": {
                    "type": "boolean",
                    "description": (
                        "是否持久化任务。"
                        "true 表示进程重启后仍可恢复；"
                        "false 表示仅在当前进程会话中存在。"
                    ),
                    "default": True,
                },
            },
            "required": [
                "cron",
                "prompt",
            ],
            "additionalProperties": False,
        },
    },
    {
        "name": "list_crons",
        "description": (
            "列出当前所有可见的 Cron 任务计划，"
            "包括持久化任务和当前会话任务。"
            "返回任务 ID、Cron 表达式、业务时区、"
            "下一次触发时间、持久化类型和投递状态。"
            "在取消任务前，如果不知道准确 Job ID，"
            "应先调用本工具查询。"
        ),
        "input_schema": {
            "type": "object",
            "properties": {},
            "additionalProperties": False,
        },
    },
    {
        "name": "cancel_cron",
        "description": (
            "根据 Cron Job ID 取消一条任务计划。"
            "取消后，该任务不会再产生新的定时执行轮次。"
            "如果任务已经进入排队或投递状态，"
            "相关待处理投递也会一并清除。"
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "job_id": {
                    "type": "string",
                    "description": ("需要取消的 Cron Job ID，格式为 cron_ 加 8 位十六进制字符。"),
                    "pattern": (r"^cron_[0-9a-f]{8}$"),
                }
            },
            "required": ["job_id"],
            "additionalProperties": False,
        },
    },
]

# S14：连接外部 MCP Server 的入口工具。
# 连接成功后，下一轮模型请求会动态看到该 Server 暴露的工具。
MCP_CONNECT_TOOL: dict[str, Any] = {
    "name": "connect_mcp",
    "description": (
        "连接一个可用的 MCP 外部工具 Server，并发现它暴露的工具。"
        "连接成功后，下一轮模型调用会获得命名空间工具。"
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "name": {
                "type": "string",
                "description": "要连接的 MCP Server 名称，例如 docs 或 deploy。",
                "minLength": 1,
                "maxLength": 64,
            }
        },
        "required": ["name"],
        "additionalProperties": False,
    },
}

TOOLS.append(MCP_CONNECT_TOOL)


# S16：模型只能选择宿主预先注册的 Workflow，不能上传脚本或元数据。
WORKFLOW_TOOL: dict[str, Any] = {
    "name": "Workflow",
    "description": (
        "运行一个宿主预先注册的可信 Workflow。"
        "适合步骤和输出结构已经明确的固定编排；"
        "可使用已有 run_id 恢复失败运行。"
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "name": {
                "type": "string",
                "description": "宿主 Workflow Registry 中的名称。",
                "minLength": 1,
                "maxLength": 64,
            },
            "args": {
                "type": "object",
                "description": "传给可信 Workflow 的 JSON 参数。",
            },
            "resume_from_run_id": {
                "type": "string",
                "description": "恢复既有运行时使用的 wf_... Run ID。",
                "pattern": "^wf_[0-9a-f]{16}$",
            },
        },
        "required": ["name"],
        "additionalProperties": False,
    },
}

TOOLS.append(WORKFLOW_TOOL)


TEAM_SEND_MESSAGE_TOOL: dict[str, Any] = {
    "name": "send_message",
    "description": "向 Lead 或另一个已注册 Teammate 发送一条持久化团队消息。",
    "input_schema": {
        "type": "object",
        "properties": {
            "recipient": {
                "type": "string",
                "pattern": "^[a-z][a-z0-9_-]{0,63}$",
            },
            "content": {"type": "string", "minLength": 1, "maxLength": 20000},
        },
        "required": ["recipient", "content"],
        "additionalProperties": False,
    },
}

TEAM_SUBMIT_PLAN_TOOL: dict[str, Any] = {
    "name": "submit_plan",
    "description": (
        "向 Lead 提交当前任务版本的执行计划。"
        "计划获批前，write_file、edit_file、run_command 等副作用工具会被硬门禁拒绝。"
    ),
    "input_schema": {
        "type": "object",
        "properties": {"plan": {"type": "string", "minLength": 1, "maxLength": 20000}},
        "required": ["plan"],
        "additionalProperties": False,
    },
}

TEAM_LEAD_TOOLS: list[dict[str, Any]] = [
    {
        "name": "spawn_teammate",
        "description": (
            "在用户批准后启动一个持久 Teammate。可选指定已存在的 pending task_id；"
            "该任务会在启动线程前先被原子认领。"
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "name": {"type": "string", "pattern": "^[a-z][a-z0-9_-]{0,63}$"},
                "role": {"type": "string", "minLength": 1, "maxLength": 200},
                "prompt": {"type": "string", "minLength": 1, "maxLength": 20000},
                "task_id": {
                    "type": ["string", "null"],
                    "pattern": "^task_[0-9a-f]{8}$",
                    "default": None,
                },
                "require_plan": {"type": "boolean", "default": False},
            },
            "required": ["name", "role", "prompt"],
            "additionalProperties": False,
        },
    },
    {
        "name": "list_teammates",
        "description": "列出团队成员、线程状态和当前任务。",
        "input_schema": {"type": "object", "properties": {}, "additionalProperties": False},
    },
    TEAM_SEND_MESSAGE_TOOL,
    {
        "name": "request_teammate_plan",
        "description": "要求指定 Teammate 为当前任务版本提交计划。",
        "input_schema": {
            "type": "object",
            "properties": {
                "name": {"type": "string"},
                "instruction": {"type": "string", "minLength": 1, "maxLength": 20000},
            },
            "required": ["name", "instruction"],
            "additionalProperties": False,
        },
    },
    {
        "name": "review_teammate_plan",
        "description": "按 request_id 批准或拒绝 Teammate 提交的计划。",
        "input_schema": {
            "type": "object",
            "properties": {
                "request_id": {"type": "string", "pattern": "^req_[0-9a-f]{16}$"},
                "approve": {"type": "boolean"},
                "feedback": {"type": "string", "minLength": 1, "maxLength": 20000},
            },
            "required": ["request_id", "approve", "feedback"],
            "additionalProperties": False,
        },
    },
    {
        "name": "request_teammate_shutdown",
        "description": "向 Teammate 发起带 request_id 的平滑停止握手。",
        "input_schema": {
            "type": "object",
            "properties": {
                "name": {"type": "string"},
                "reason": {"type": "string", "minLength": 1, "maxLength": 20000},
            },
            "required": ["name", "reason"],
            "additionalProperties": False,
        },
    },
    {
        "name": "create_worktree",
        "description": (
            "为 pending 任务创建独立 Git Worktree 并绑定。Worktree 是工作目录隔离，"
            "不是安全沙箱；清理只能由宿主执行。"
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "name": {
                    "type": "string",
                    "pattern": "^[a-zA-Z0-9][a-zA-Z0-9._-]{0,99}$",
                },
                "task_id": {"type": "string", "pattern": "^task_[0-9a-f]{8}$"},
            },
            "required": ["name", "task_id"],
            "additionalProperties": False,
        },
    },
]

# 主 Agent 使用完整工具集合；Teammate 仍由下面的白名单重新构造，
# 不会继承 spawn、Worktree 或审批等 Lead-only 能力。
TOOLS.extend(TEAM_LEAD_TOOLS)


_TEAMMATE_BASE_TOOL_NAMES = frozenset(
    {
        "list_files",
        "glob_files",
        "read_file",
        "search_text",
        "write_file",
        "edit_file",
        "run_command",
        "list_tasks",
        "get_task",
        "complete_task",
    }
)

TEAMMATE_TOOLS: list[dict[str, Any]] = [
    *(tool for tool in TOOLS if tool["name"] in _TEAMMATE_BASE_TOOL_NAMES),
    TEAM_SEND_MESSAGE_TOOL,
    TEAM_SUBMIT_PLAN_TOOL,
]
