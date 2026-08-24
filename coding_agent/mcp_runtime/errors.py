"""Coding Agent MCP 集成层使用的异常类型。"""


class MCPRuntimeError(Exception):
    """所有可预期 MCP Runtime 错误的基类。"""


class MCPValidationError(MCPRuntimeError):
    """MCP Server、工具定义或调用参数不符合本地约束。"""


class MCPToolNameCollisionError(MCPValidationError):
    """多个外部工具规范化后映射到了同一个模型工具名。"""


class MCPConnectionError(MCPRuntimeError):
    """MCP Server 连接、初始化或能力发现失败。"""


class MCPToolCallError(MCPRuntimeError):
    """MCP 工具调用失败。"""
