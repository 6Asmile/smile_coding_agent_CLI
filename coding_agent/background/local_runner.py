"""使用现有安全命令工具实现的本地后台 Runner。"""

from __future__ import annotations

from coding_agent.background.runner import (
    BackgroundRunResult,
)
from coding_agent.command_tools import (
    MAX_COMMAND_OUTPUT_BYTES,
    CommandExecutionResult,
    run_command,
)


class LocalCommandRunner:
    """
    在本地受限子进程中执行后台命令。

    该类本身不创建线程。
    BackgroundManager 会在线程中调用 run()。

    当前 Runner 复用 command_tools.run_command，
    因而继承已有的程序白名单、工作区边界、超时、
    输出限制和最小环境变量保护。
    """

    def run(
        self,
        *,
        program: str,
        arguments: tuple[str, ...],
        timeout_seconds: int,
    ) -> BackgroundRunResult:
        """执行命令并转换为 BackgroundRunResult。"""

        execution_result = run_command(
            program=program,
            # 现有 run_command 接收 list[str]，
            # BackgroundJob 内部保存的是不可变 tuple，
            # 因此只在调用边界临时转换。
            arguments=list(arguments),
            timeout_seconds=timeout_seconds,
        )

        output = self._format_output(
            execution_result
        )

        if execution_result.timed_out:
            return BackgroundRunResult.timed_out_result(
                output=output,
                error=(
                    f"后台命令执行超过 "
                    f"{timeout_seconds} 秒"
                ),
            )

        if execution_result.exit_code == 0:
            return BackgroundRunResult.completed(
                output=output,
            )

        if execution_result.exit_code is not None:
            return BackgroundRunResult.process_failed(
                output=output,
                exit_code=execution_result.exit_code,
            )

        # 按当前 run_command 的实现，
        # “未超时但没有退出代码”理论上不会出现。
        #
        # 仍然保留防御性分支，防止未来实现变化后
        # 产生无法解释的 Background Job。
        return BackgroundRunResult.worker_failed(
            output=output,
            error=(
                "命令没有超时，但未返回有效退出代码"
            ),
        )

    @staticmethod
    def _format_output(
        execution_result: CommandExecutionResult,
    ) -> str:
        """
        保留真实命令输出，并显式标注截断状态。

        Background Job 不应该假装拿到了完整输出。
        如果底层只读取了前 64 KiB，必须将这一事实
        一并传给后续 Agent。
        """

        output = execution_result.output

        if not execution_result.output_truncated:
            return output

        truncation_notice = (
            "[Harness 提示：命令输出超过 "
            f"{MAX_COMMAND_OUTPUT_BYTES} 字节，"
            "当前只保留了前半部分。]"
        )

        if not output:
            return truncation_notice

        return (
            f"{output}\n\n"
            f"{truncation_notice}"
        )