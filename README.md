# Coding Agent CLI

一个从零实现的、可验证的 Coding Agent 命令行 Harness。项目重点不是“把模型接上就能聊天”，而是把模型调用、工具执行、权限审批、上下文控制、记忆、任务恢复和外部扩展组织成一条可测试的运行链路。

> 当前版本是学习与工程验证项目，不是已经通过生产安全审计的通用沙箱。README 中的“已支持”只表示代码和测试已经覆盖的能力；“已知隐患”明确列出尚未完成的生产化工作。

## 项目定位

本项目沿着 `shareAI-lab/learn-claude-code` 的学习路线，从一个最小 Agent Loop 逐步扩展为 CLI Harness：

```mermaid
flowchart LR
    U[用户自然语言任务] --> CLI[CLI 控制层]
    CLI --> S[Workspace / Session]
    S --> L[模型—工具—观察循环]
    L --> H[Hook 与权限审批]
    H --> T[文件 / 搜索 / 命令 / 后台工具]
    L --> C[上下文预算与压缩]
    L --> M[跨会话 Memory]
    L --> R[Task / Cron / Workflow]
    L --> X[MCP / Subagent / Team]
    T --> O[受控工具结果]
    O --> L
```

## 已实现能力

- **Agent Loop**：模型输出文本或 Tool Use，Harness 校验、执行工具并把结果回填到下一轮。
- **Workspace / Session / Task**：工作区是文件访问边界；Session 保存连续对话；Task 记录一次运行的归属、状态和摘要。
- **工具与权限**：工具 Schema 校验、路径边界、命令预检、写入审批、Hook 链和工具错误回填。
- **上下文工程**：工具结果大小预算、重复读取保护、消息原子分组、上下文指标和有限压缩恢复。
- **Memory**：结构化长期记忆、文件持久化、召回、提取、合并、版本和敏感信息拒绝。
- **长任务**：持久化 Task 状态机、后台 Job、终态通知、Cron 至少一次投递、Workflow Journal 与恢复。
- **协作与扩展**：Subagent、Team 消息总线、Worktree 隔离，以及带命名空间和宿主权限策略的 MCP 最小闭环。
- **测试体系**：pytest 单元测试、契约测试、轨迹/Hook 验证和少量真实模型在线 Smoke 脚本。

## 环境要求

- Windows、Python 3.12+
- [uv](https://docs.astral.sh/uv/)
- 一个兼容 Anthropic Messages API 的模型服务（示例使用 DeepSeek Anthropic 兼容接口）
- 可选：Docker Desktop 与 PostgreSQL 17，用于 Session 持久化实验

## 安装与配置

在项目根目录执行：

```powershell
uv sync
Copy-Item .env.example .env
```

然后编辑 `.env`，只在本机填写真实值：

```dotenv
ANTHROPIC_API_KEY=你的模型密钥
ANTHROPIC_BASE_URL=https://api.deepseek.com/anthropic
MODEL_ID=deepseek-v4-flash
# 可选：启用 PostgreSQL Session 持久化
# SESSION_DATABASE_URL=postgresql://coding_agent:本地开发密码@127.0.0.1:55432/coding_agent
```

`.env` 已被 Git 忽略，不能把真实密钥写入 README、Memory、日志或提交历史。

### 启动 PostgreSQL（可选）

```powershell
docker compose -f compose.session.yaml up -d
```

Compose 文件中的账号和密码只用于本机学习，不能直接用于生产环境。停止容器：

```powershell
docker compose -f compose.session.yaml down
```

## 启动 CLI

推荐使用 uv 的项目脚本：

```powershell
uv run coding-agent
```

也可以使用模块方式：

```powershell
uv run python -m coding_agent
```

在 PyCharm 中可建立一个 Python Module 运行配置，模块名填写 `coding_agent`，工作目录选择本项目根目录，解释器选择 uv 创建的 `.venv`。

CLI 启动时会把当前目录识别为默认项目根目录；如果需要显式切换到另一个项目，应使用 `/workspace use <path>`，而不是让模型猜路径。切换前 Harness 会检查路径存在、是否为目录以及是否可读写；没有权限时会拒绝创建工作区。

## CLI 常用命令

```text
/help                       查看全部 CLI 指令
/workspace                  查看当前工作区、状态目录和活动 Session
/workspace list             列出 CLI 登记过的项目
/workspace use <path>       显式切换工作区根目录
/workspace reset            回到 CLI 启动时识别的项目根目录
/session                    查看当前 Session
/session list               列出当前工作区的 Session
/session list --all         列出 CLI 登记的全部项目 Session
/session new [name]         创建并切换到新的 Session
/session use <name>         切换已有 Session
/session clear              清空当前 Session 的短期上下文
/task list                  查看当前工作区的任务摘要
/task show <task_id>        查看单个任务摘要
/goal status                查看当前 Goal 状态
/run                        提交多行自然语言任务（单独一行输入）
/exit                       退出 CLI
```

普通输入使用自然语言即可，例如：

```text
请找到定义 hello 函数的文件，读取它，并说明函数返回什么。
```

模型可以自行填充工具参数，但最终参数仍会经过本地 Schema、路径和权限校验；自然语言不是绕过安全边界的方式。

## 测试与质量检查

```powershell
uv run pytest
uv run ruff check .
```

真实模型、PostgreSQL、MCP 和后台任务的在线验证脚本位于 `scripts/`。在线脚本可能消耗模型额度或依赖本机服务，运行前先检查 `.env`、Docker 容器和网络状态。测试通过只代表对应层的行为被验证，不等于生产环境可用。

## 目录结构

```text
coding_agent/
  agent_loop.py          主循环与 CLI 入口
  command_tools.py       命令工具与预检
  workspace_tools.py     工作区边界和文件工具
  permissions.py         权限策略
  hooks.py               Hook 链
  context/               上下文预算、指标和压缩
  memory/                Memory 提取、召回、持久化与合并
  tasks/                 Task 状态机、锁和文件存储
  background/            后台 Job 与终态通知
  cron/                  Cron 表达式、调度和至少一次投递
  workflows/             固定工作流、Journal 和恢复
  mcp_runtime/           MCP 服务器连接、发现、命名和工具池
  teams/                 多 Agent 协作、消息和 Worktree
tests/                   确定性单元测试
scripts/                 契约、在线 Smoke 和回归验证
docs/coding-agent-vault/ 学习过程与工程复盘知识库
```

## 已知隐患与生产化路线

1. **命令执行还不是操作系统级沙箱。** 当前只允许一组受控命令和参数，但被批准的 Python 脚本仍可能以当前 Windows 用户权限访问网络、文件和子进程。生产环境应使用容器/沙箱、最小权限账户、资源配额、网络出口策略和进程树清理。
2. **本地状态默认是文件存储。** Session、Registry、Task 和 Memory 的本地文件没有加密；PostgreSQL 方案还需要连接池、迁移、备份、租户隔离和更严格的乐观并发控制。
3. **MCP 当前是最小运行时。** 真实生产接入还需要标准传输、认证、TLS、连接超时、重连、服务端隔离、工具版本和输出大小限制，不能把远端 MCP 服务器当作可信进程。
4. **后台与 Cron 是至少一次语义。** 进程崩溃、重复投递和网络重试都可能导致任务再次执行；非幂等动作必须使用业务幂等键、Outbox/Inbox 或人工审批。
5. **文件写入仍需更强的一致性保护。** 当前已有审批和边界检查，但生产环境还应加入原子临时文件、哈希/CAS、差异预览、并发冲突检测、备份和回滚。
6. **上下文长度控制是启发式的。** 当前字符预算不等于供应商精确 Token；还需要按模型接入 tokenizer、输入/输出预算、费用预算、P95/P99 延迟和失败样本评估。
7. **提示注入仍是业务风险。** `AGENTS.md`、Skill、MCP 描述和工作区文件都可能包含诱导模型越权的文本。真正的权限必须由 Host 代码执行，不能依赖 Prompt 自觉。
8. **可观测性仍应继续加强。** 生产落地需要结构化日志、Trace/Span、工具错误率、审批拒绝率、Token/费用、任务成功率、恢复成功率和敏感数据脱敏。

因此，本项目适合作为“可审计 Agent Harness”的学习和原型基础；上线前仍应补齐沙箱、身份认证、密钥管理、数据库治理、监控告警、压测和安全评审。

## 相关学习资料

- [learn-claude-code](https://github.com/shareAI-lab/learn-claude-code)：从最小 Agent Loop 逐步学习工程机制。
- [DeepAgents](https://github.com/hezi-agent/DeepAgents)：对比更完整的 Agent 编排思路。
- [小林 Coding](https://xiaolincoding.com/)：操作系统、网络、数据库、并发与后端基础。
- [小林面试笔记](https://xiaolinnote.com/)：Agent、LLM 应用和面试专题。

## 许可证

本项目采用 [MIT License](LICENSE)，版权归 `Asmile` 所有。

MIT 许可证允许在保留版权和许可声明的前提下使用、复制、修改、合并、发布和再许可本项目。第三方依赖、参考项目和外部资料仍需分别遵守其各自的许可证与使用条款。
