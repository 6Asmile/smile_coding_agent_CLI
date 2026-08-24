"""受工作区边界和资源上限保护的命令执行工具。"""

import json
import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryFile
from typing import Final

from coding_agent.workspace_tools import (
    WORKSPACE_ROOT,
    get_workspace_root,
    resolve_workspace_path,
)

_DEFAULT_COMMAND_WORKSPACE_ROOT = WORKSPACE_ROOT


def get_command_workspace_root() -> Path:
    """返回命令工作区，并兼容旧测试对本模块常量的显式注入。"""

    active_root = get_workspace_root()
    if (
        active_root == _DEFAULT_COMMAND_WORKSPACE_ROOT
        and WORKSPACE_ROOT != _DEFAULT_COMMAND_WORKSPACE_ROOT
    ):
        return Path(WORKSPACE_ROOT).resolve()
    return active_root

# 第一阶段只开放 Coding Agent 真正需要的三个程序入口。
ALLOWED_PROGRAMS: Final[frozenset[str]] = frozenset(
    {
        "python",
        "pytest",
        "ruff",
    }
)

# 防止模型一次提交过多命令参数。
MAX_COMMAND_ARGUMENTS = 30

# 防止单个参数异常巨大，撑爆日志和审批界面。
MAX_COMMAND_ARGUMENT_CHARS = 500

# 默认命令执行时间。
DEFAULT_COMMAND_TIMEOUT_SECONDS = 20

# 模型最多只能请求 30 秒超时。
MAX_COMMAND_TIMEOUT_SECONDS = 30

# 命令输出最多返回 64 KiB。
MAX_COMMAND_OUTPUT_BYTES = 64 * 1024

# pytest 中暂时禁止这些可以改变加载路径或加载额外插件的参数。
DENIED_PYTEST_OPTIONS: Final[frozenset[str]] = frozenset(
    {
        "-c",
        "-p",
        "--basetemp",
        "--confcutdir",
        "--rootdir",
    }
)

# 第一阶段只允许 Ruff 做检查，不允许它绕过 edit_file 自动修改代码。
DENIED_RUFF_OPTIONS: Final[frozenset[str]] = frozenset(
    {
        "--fix",
        "--fix-only",
        "--unsafe-fixes",
    }
)


@dataclass(frozen=True, slots=True)
class CommandExecutionResult:
    """一次受限命令执行的结构化结果。"""

    program: str
    arguments: tuple[str, ...]
    exit_code: int | None
    output: str
    timed_out: bool
    output_truncated: bool

    @property
    def is_error(self) -> bool:
        """超时或非零退出码都视为工具执行失败。"""

        return self.timed_out or self.exit_code != 0

    def format_for_agent(self) -> str:
        """把结构化执行结果转换为适合返回模型的文本。"""

        command_display = json.dumps(
            [self.program, *self.arguments],
            ensure_ascii=False,
        )

        if self.timed_out:
            status = "执行超时"
        else:
            status = f"退出代码：{self.exit_code}"

        output = self.output

        if not output:
            output = "<命令没有产生输出>"

        result_parts = [
            f"命令：{command_display}",
            "工作目录：.",
            status,
            "输出：",
            output,
        ]

        if self.output_truncated:
            result_parts.append(
                f"\n输出超过 {MAX_COMMAND_OUTPUT_BYTES} 字节，"
                "当前结果已截断"
            )

        return "\n".join(result_parts)

def _contains_parent_reference(value: str) -> bool:
    """判断命令参数是否包含 .. 路径片段。"""

    normalized_value = value.replace("\\", "/")
    return ".." in normalized_value.split("/")


def _extract_possible_path(argument: str) -> str:
    """
    从普通参数或 --option=value 中提取可能的路径部分。

    pytest 节点选择器：
    tests/test_demo.py::test_name

    只检查前面的文件路径部分。
    """

    possible_value = argument

    if argument.startswith("-") and "=" in argument:
        _, possible_value = argument.split("=", 1)

    return possible_value.split("::", 1)[0]


def _validate_arguments(arguments: tuple[str, ...]) -> None:
    """校验模型传入的命令参数。"""

    if len(arguments) > MAX_COMMAND_ARGUMENTS:
        raise ValueError(
            f"命令参数不能超过 {MAX_COMMAND_ARGUMENTS} 个"
        )

    for argument in arguments:
        if not isinstance(argument, str):
            raise TypeError("命令参数必须全部是字符串")

        if len(argument) > MAX_COMMAND_ARGUMENT_CHARS:
            raise ValueError(
                f"单个命令参数不能超过 "
                f"{MAX_COMMAND_ARGUMENT_CHARS} 个字符"
            )

        if "\x00" in argument:
            raise ValueError("命令参数不能包含空字符")

        if "\n" in argument or "\r" in argument:
            raise ValueError("命令参数不能包含换行符")

        if _contains_parent_reference(argument):
            raise ValueError(
                "命令参数不能通过 .. 引用工作区上级目录"
            )

        possible_path = _extract_possible_path(argument)

        if possible_path and Path(possible_path).is_absolute():
            raise ValueError("命令参数不能包含绝对路径")


def _option_is_denied(
    argument: str,
    denied_options: frozenset[str],
) -> bool:
    """检查参数是否等于或以 option=value 形式使用禁用选项。"""

    if argument in denied_options:
        return True

    return any(
        argument.startswith(f"{option}=")
        for option in denied_options
    )


def _build_command(
    program: str,
    arguments: tuple[str, ...],
) -> tuple[str, ...]:
    """把受限程序名转换为不经过 Shell 的真实 argv。"""

    normalized_program = program.strip().lower()

    if normalized_program not in ALLOWED_PROGRAMS:
        raise ValueError(
            f"当前不允许执行程序：{program}；"
            f"允许的程序为：{', '.join(sorted(ALLOWED_PROGRAMS))}"
        )

    _validate_arguments(arguments)

    if normalized_program == "python":
        if not arguments:
            raise ValueError(
                "运行 python 时必须提供工作区内的 .py 文件"
            )

        script_argument = arguments[0]

        # 禁止 python -c 和 python -m。
        # 否则模型可以绕过程序白名单执行任意 Python 代码或模块。
        if script_argument.startswith("-"):
            raise ValueError(
                "python 当前只能运行工作区中的 .py 文件，"
                "不能使用 -c、-m 或其他解释器选项"
            )

        script_path = resolve_workspace_path(script_argument)

        if not script_path.exists():
            raise FileNotFoundError(
                f"Python 文件不存在：{script_argument}"
            )

        if not script_path.is_file():
            raise ValueError(
                f"Python 执行目标不是文件：{script_argument}"
            )

        if script_path.suffix.lower() != ".py":
            raise ValueError(
                "python 当前只能运行 .py 文件"
            )

        return (
            sys.executable,
            str(script_path),
            *arguments[1:],
        )

    if normalized_program == "pytest":
        for argument in arguments:
            if _option_is_denied(
                argument,
                DENIED_PYTEST_OPTIONS,
            ):
                raise ValueError(
                    f"pytest 当前禁止使用参数：{argument}"
                )

        return (
            sys.executable,
            "-m",
            "pytest",
            *arguments,
        )

    # Ruff 第一阶段只允许执行 ruff check。
    if not arguments or arguments[0] != "check":
        raise ValueError(
            "ruff 当前只允许使用 check 子命令"
        )

    for argument in arguments:
        if _option_is_denied(
            argument,
            DENIED_RUFF_OPTIONS,
        ):
            raise ValueError(
                f"ruff 当前禁止使用修改代码的参数：{argument}"
            )

    return (
        sys.executable,
        "-m",
        "ruff",
        *arguments,
    )


def _build_safe_environment() -> dict[str, str]:
    """
    构建子进程可见的最小环境变量。

    不把 LLM API Key 等敏感变量自动传给被执行程序。
    """

    allowed_environment_names = {
        "PATH",
        "PATHEXT",
        "SYSTEMROOT",
        "TEMP",
        "TMP",
        "WINDIR",
    }

    safe_environment = {
        name: value
        for name, value in os.environ.items()
        if name.upper() in allowed_environment_names
    }

    # 统一 Python 子进程的 UTF-8 行为。
    safe_environment["PYTHONUTF8"] = "1"
    safe_environment["PYTHONIOENCODING"] = "utf-8"

    return safe_environment

def validate_command_request(
    *,
    program: str,
    arguments: list[str] | tuple[str, ...] | None = None,
    timeout_seconds: int = DEFAULT_COMMAND_TIMEOUT_SECONDS,
) -> tuple[str, tuple[str, ...]]:
    """
    在不启动子进程的前提下校验命令请求。

    后台命令必须在返回“已经接受”之前完成一次安全校验，
    否则模型可能先拿到 Background Job ID，
    随后才发现程序、参数或路径根本不合法。

    返回值是：

    - 规范化后的程序名称；
    - 不可变参数元组。
    """

    if not isinstance(program, str):
        raise TypeError(
            "program 必须是字符串"
        )

    normalized_program = program.strip().lower()

    if arguments is None:
        normalized_arguments: tuple[str, ...] = ()
    elif isinstance(arguments, list | tuple):
        normalized_arguments = tuple(arguments)
    else:
        raise TypeError(
            "arguments 必须是字符串列表、字符串元组或 None"
        )

    if (
        not isinstance(timeout_seconds, int)
        or isinstance(timeout_seconds, bool)
        or timeout_seconds < 1
        or timeout_seconds > MAX_COMMAND_TIMEOUT_SECONDS
    ):
        raise ValueError(
            f"timeout_seconds 必须是 1 到 "
            f"{MAX_COMMAND_TIMEOUT_SECONDS} 之间的整数"
        )

    # _build_command 不会真正启动子进程。
    #
    # 它只负责检查：
    #
    # - 程序是否在白名单；
    # - 参数数量和长度；
    # - 是否包含绝对路径或上级路径；
    # - Python 文件是否真实存在；
    # - pytest/ruff 是否使用禁止参数；
    # - 最终 argv 是否能够安全构建。
    _build_command(
        program=normalized_program,
        arguments=normalized_arguments,
    )

    return (
        normalized_program,
        normalized_arguments,
    )

def run_command(
    program: str,
    arguments: list[str] | tuple[str, ...] | None = None,
    timeout_seconds: int = DEFAULT_COMMAND_TIMEOUT_SECONDS,
) -> CommandExecutionResult:
    """在固定工作区中执行一个受限程序。"""

    normalized_program, normalized_arguments = (
        validate_command_request(
            program=program,
            arguments=arguments,
            timeout_seconds=timeout_seconds,
        )
    )

    # 这里故意再次构造命令。
    #
    # validate_command_request() 用于提交前预检；
    # 真正执行时仍必须重新检查，因为预检和执行之间，
    # 文件系统状态可能已经发生变化。
    #
    # 例如预检时 hello.py 存在，
    # 但线程真正执行前文件被删除。
    command = _build_command(
        program=normalized_program,
        arguments=normalized_arguments,
    )

    creation_flags = 0

    if os.name == "nt":
        # 避免在 Windows 上为子进程弹出额外控制台窗口。
        creation_flags = subprocess.CREATE_NO_WINDOW

    timed_out = False

    # 输出先写入临时文件，不直接无限累积在 Python 内存中。
    with TemporaryFile(mode="w+b") as output_file:
        process = subprocess.Popen(
            command,
            cwd=get_command_workspace_root(),
            stdin=subprocess.DEVNULL,
            stdout=output_file,
            stderr=subprocess.STDOUT,
            shell=False,
            env=_build_safe_environment(),
            creationflags=creation_flags,
        )

        try:
            process.wait(
                timeout=timeout_seconds
            )
        except subprocess.TimeoutExpired:
            timed_out = True

            # 当前进程已经超过时限，强制终止并回收。
            process.kill()
            process.wait()

        output_file.flush()
        output_file.seek(0)

        # 多读取一个字节，
        # 只用于判断真实输出是否超过上限。
        raw_output = output_file.read(
            MAX_COMMAND_OUTPUT_BYTES + 1
        )

    output_truncated = (
        len(raw_output)
        > MAX_COMMAND_OUTPUT_BYTES
    )

    visible_output = raw_output[
        :MAX_COMMAND_OUTPUT_BYTES
    ].decode(
        "utf-8",
        errors="replace",
    )

    return CommandExecutionResult(
        program=normalized_program,
        arguments=normalized_arguments,
        exit_code=(
            None
            if timed_out
            else process.returncode
        ),
        output=visible_output.rstrip(),
        timed_out=timed_out,
        output_truncated=output_truncated,
    )
