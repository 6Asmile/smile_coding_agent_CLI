"""后台命令 Runner 的抽象契约和执行结果。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True, slots=True)
class BackgroundRunResult:
    """
    BackgroundRunner 返回的不可变执行结果。

    Runner 只负责描述命令执行结果，
    不负责决定 BackgroundJob 的生命周期转换。
    状态转换由 BackgroundManager 统一处理。
    """

    # 命令产生的标准输出和标准错误组合文本。
    #
    # 当前阶段使用字符串保存；
    # 后续如果输出很大，可以替换为日志文件路径或对象存储引用。
    output: str

    # 子进程退出代码。
    #
    # 0 表示正常成功；
    # 非零值表示程序自身执行失败；
    # Worker 异常或超时时不存在退出代码，因此为 None。
    exit_code: int | None

    # Runner 或 Worker 层面的错误。
    #
    # 例如子进程无法启动、Docker API 调用失败。
    # 普通程序返回非零退出码不属于 Worker error。
    error: str | None = None

    # 是否因为超过 timeout_seconds 而终止。
    timed_out: bool = False

    def __post_init__(self) -> None:
        """校验 Runner 执行结果中的数据不变量。"""

        if not isinstance(self.output, str):
            raise TypeError(
                "BackgroundRunResult.output 必须是字符串"
            )

        if (
            self.exit_code is not None
            and (
                not isinstance(self.exit_code, int)
                or isinstance(self.exit_code, bool)
            )
        ):
            raise TypeError(
                "BackgroundRunResult.exit_code "
                "必须是整数或 None"
            )

        if not isinstance(self.timed_out, bool):
            raise TypeError(
                "BackgroundRunResult.timed_out 必须是布尔值"
            )

        if self.error is not None:
            if not isinstance(self.error, str):
                raise TypeError(
                    "BackgroundRunResult.error "
                    "必须是字符串或 None"
                )

            if not self.error.strip():
                raise ValueError(
                    "BackgroundRunResult.error 不能为空"
                )

        self._validate_result_invariants()

    def _validate_result_invariants(self) -> None:
        """校验成功、失败和超时结果之间不能互相矛盾。"""

        if self.timed_out:
            if self.exit_code is not None:
                raise ValueError(
                    "超时结果不能包含 exit_code"
                )

            if self.error is None:
                raise ValueError(
                    "超时结果必须包含错误说明"
                )

            return

        if self.error is not None:
            # error 表示 Runner/Worker 自身异常，
            # 此时命令没有得到可信的退出码。
            if self.exit_code is not None:
                raise ValueError(
                    "Worker 错误不能同时包含 exit_code"
                )

            return

        if self.exit_code is None:
            raise ValueError(
                "非超时、非 Worker 错误结果必须包含 exit_code"
            )

    @classmethod
    def completed(
        cls,
        *,
        output: str,
    ) -> BackgroundRunResult:
        """创建一条命令执行成功的结果。"""

        return cls(
            output=output,
            exit_code=0,
            error=None,
            timed_out=False,
        )

    @classmethod
    def process_failed(
        cls,
        *,
        output: str,
        exit_code: int,
    ) -> BackgroundRunResult:
        """创建一条子进程返回非零退出码的结果。"""

        if (
            not isinstance(exit_code, int)
            or isinstance(exit_code, bool)
            or exit_code == 0
        ):
            raise ValueError(
                "process_failed 的 exit_code "
                "必须是非零整数"
            )

        return cls(
            output=output,
            exit_code=exit_code,
            error=None,
            timed_out=False,
        )

    @classmethod
    def worker_failed(
        cls,
        *,
        output: str,
        error: str,
    ) -> BackgroundRunResult:
        """创建一条 Runner 或 Worker 自身失败的结果。"""

        return cls(
            output=output,
            exit_code=None,
            error=error,
            timed_out=False,
        )

    @classmethod
    def timed_out_result(
        cls,
        *,
        output: str,
        error: str = "后台命令执行超时",
    ) -> BackgroundRunResult:
        """创建一条命令执行超时的结果。"""

        return cls(
            output=output,
            exit_code=None,
            error=error,
            timed_out=True,
        )


class BackgroundRunner(Protocol):
    """
    后台命令执行器协议。

    Protocol 是 Python 的结构化接口：
    实现类不需要显式继承 BackgroundRunner，
    只要提供相同签名的 run() 方法即可被 Manager 使用。
    """

    def run(
        self,
        *,
        program: str,
        arguments: tuple[str, ...],
        timeout_seconds: int,
    ) -> BackgroundRunResult:
        """
        同步执行一次命令并返回结构化结果。

        BackgroundManager 会在线程中调用这个同步方法，
        因此 Runner 本身不需要创建线程。
        """