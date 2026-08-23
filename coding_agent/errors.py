"""Coding Agent 的领域异常。"""


class SubagentExecutionError(RuntimeError):
    """
    表示子 Agent 已知且可以隔离的执行失败。

    这类错误可以转换成 is_error=True 的工具结果，
    交给 Main Agent 决定降级方案。

    未知程序异常不应该包装成该类型。
    """

class ContextProtocolError(RuntimeError):
    """
    表示 Agent 消息历史违反模型工具调用协议。

    这是内部状态或程序逻辑错误，
    不应被伪装成普通工具失败。
    """