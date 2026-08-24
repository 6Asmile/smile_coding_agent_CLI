"""后台命令提交前预校验与工具 Schema 测试。"""

from pathlib import Path

import pytest

from coding_agent import command_tools, workspace_tools
from coding_agent.command_tools import validate_command_request
from coding_agent.tool_schemas import TOOLS


@pytest.fixture
def isolated_workspace(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> Path:
    """将命令路径校验临时指向隔离工作区。"""

    monkeypatch.setattr(command_tools, "WORKSPACE_ROOT", tmp_path)
    monkeypatch.setattr(workspace_tools, "WORKSPACE_ROOT", tmp_path)
    return tmp_path


def find_run_command_schema() -> dict[str, object]:
    """从工具注册表中找到 run_command Schema。"""

    return next(
        tool
        for tool in TOOLS
        if tool["name"] == "run_command"
    )


def test_prevalidation_normalizes_without_starting_process(
    isolated_workspace: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """合法请求应被规范化，但预检绝不能启动子进程。"""

    (isolated_workspace / "hello.py").write_text(
        'print("hello")\n',
        encoding="utf-8",
    )

    def forbidden_popen(*args: object, **kwargs: object) -> None:
        del args, kwargs
        raise AssertionError("预校验不允许启动子进程")

    monkeypatch.setattr(
        command_tools.subprocess,
        "Popen",
        forbidden_popen,
    )

    program, arguments = validate_command_request(
        program="  PYTHON  ",
        arguments=["hello.py"],
        timeout_seconds=5,
    )

    assert program == "python"
    assert arguments == ("hello.py",)


@pytest.mark.parametrize(
    (
        "program",
        "arguments",
        "expected_exception",
        "expected_error",
    ),
    [
        (
            "powershell",
            ["Get-ChildItem"],
            ValueError,
            "当前不允许执行程序",
        ),
        (
            "python",
            ["-c", "print('unsafe')"],
            ValueError,
            "不能使用 -c、-m",
        ),
        (
            "python",
            ["missing.py"],
            FileNotFoundError,
            "Python 文件不存在",
        ),
        (
            "ruff",
            ["check", "--fix", "."],
            ValueError,
            "禁止使用修改代码的参数",
        ),
    ],
    ids=[
        "program-not-allowed",
        "python-c-denied",
        "missing-script",
        "ruff-fix-denied",
    ],
)
def test_prevalidation_rejects_unsafe_request(
    isolated_workspace: Path,
    program: str,
    arguments: list[str],
    expected_exception: type[Exception],
    expected_error: str,
) -> None:
    """明显非法请求必须在创建 Background Job 前拒绝。"""

    del isolated_workspace

    with pytest.raises(
        expected_exception,
        match=expected_error,
    ):
        validate_command_request(
            program=program,
            arguments=arguments,
            timeout_seconds=5,
        )


@pytest.mark.parametrize(
    "timeout",
    [True, False, 0, 31, 1.5, "5", None],
)
def test_prevalidation_rejects_invalid_timeout(
    isolated_workspace: Path,
    timeout: object,
) -> None:
    """bool 和非整数不能利用 Python 数值兼容性绕过超时边界。"""

    (isolated_workspace / "hello.py").write_text(
        'print("hello")\n',
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="timeout_seconds"):
        validate_command_request(
            program="python",
            arguments=["hello.py"],
            timeout_seconds=timeout,  # type: ignore[arg-type]
        )


def test_run_command_schema_exposes_explicit_background_flag() -> None:
    """模型只能通过明确的布尔字段选择后台执行。"""

    tool = find_run_command_schema()
    input_schema = tool["input_schema"]
    assert isinstance(input_schema, dict)

    properties = input_schema["properties"]
    assert isinstance(properties, dict)

    background_schema = properties["run_in_background"]
    assert background_schema == {
        "type": "boolean",
        "description": (
            "是否把命令提交到后台执行。"
            "默认为 false，表示当前工具调用等待命令完成。"
            "只有需要在执行命令期间继续调查、读取或处理"
            "其他独立工作时，才显式设置为 true。"
            "后台执行不会绕过命令审批和安全校验。"
        ),
        "default": False,
    }
    assert "run_in_background" not in input_schema["required"]
    assert input_schema["additionalProperties"] is False


def test_existing_synchronous_command_still_works(
    isolated_workspace: Path,
) -> None:
    """加入预检函数后，原有同步执行行为必须保持兼容。"""

    (isolated_workspace / "sync.py").write_text(
        'print("同步回归通过")\n',
        encoding="utf-8",
    )

    result = command_tools.run_command(
        program="python",
        arguments=["sync.py"],
        timeout_seconds=5,
    )

    assert result.exit_code == 0
    assert result.output == "同步回归通过"
    assert result.timed_out is False
