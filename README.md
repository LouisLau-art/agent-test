# miniagent：最小可用 Agent

> 笔试题 vibe coding 部分：不依赖任何 agent 框架（langgraph / langchain / openhands 等），
> 从零实现一个"最小可用 Agent"——支持工具调用、上下文压缩、独立会话与 JSONL 持久化。

## 项目简介

本项目用纯 Python 自研 Agent Runtime，只依赖 `openai`（SDK 仅作 HTTP 客户端）与
`python-dotenv`。核心能力：

- **工具调用**：通过 OpenAI 原生 function calling 让模型调用内置工具（calculator /
  search / todo / weather），支持多步工具链与失败重试；
- **记忆与压缩**：完整对话历史常驻 context，超限时用 LLM 生成"对话摘要"压缩
  （失败降级为截断），保证长对话可继续追问；
- **独立会话**：每个会话独立的上下文与待办状态，JSONL 追加持久化到 `sessions/`，
  可随时切换/恢复。

## 目录结构

```
agent-test/
├── README.md              # 本文档
├── pyproject.toml         # uv 项目（name=miniagent）
├── .env.example           # 环境变量示例
├── .gitignore
├── src/miniagent/
│   ├── __init__.py
│   ├── config.py          # env 配置 → dataclass Config
│   ├── llm.py             # LLMClient：OpenAI 兼容 chat completions + 指数退避重试
│   ├── tools.py           # ToolRegistry + @tool 装饰器 + ToolResult
│   ├── builtin_tools.py   # calculator / search / todo / weather
│   ├── parser.py          # AssistantMessage + 输出解析（原生 tool_calls + 文本回退）
│   ├── context.py         # ContextManager：历史、轮次/长度上限、压缩（摘要/降级截断）
│   ├── session.py         # Session + SessionManager（独立会话、JSONL 持久化）
│   ├── trace.py           # 结构化执行日志（JSONL）
│   ├── runtime.py         # AgentRuntime 主循环 + 异常处理
│   └── cli.py             # 终端 REPL（python -m miniagent 入口）
├── tests/
│   ├── conftest.py        # MockLLM fixture 等公共设施
│   ├── test_tools.py / test_parser.py / test_session.py
│   ├── test_context.py / test_runtime.py
│   └── integration_test.py  # 真实 API 冒烟（无 key 时自动跳过）
└── sessions/              # 运行时 session 持久化目录（gitignore）
```

## 快速开始

```bash
# 1. 安装依赖（Python 3.14 + uv）
uv sync

# 2. 配置环境变量
cp .env.example .env
#   然后编辑 .env 填入 AGENT_LLM_API_KEY（或直接复用已有的 EDA_AI_API_URL / EDA_AI_API_KEY）

# 3. 运行测试（integration 无 key 时自动跳过）
uv run pytest -q

# 4. 启动交互式 REPL
uv run python -m miniagent

# 管道输入（自动化演示，跑完即退出）
echo "帮我算 123*456 并把 写周报 记入待办" | uv run python -m miniagent
```

## 环境变量

| 变量 | 默认值 | 说明 |
| --- | --- | --- |
| `AGENT_LLM_BASE_URL` | `$EDA_AI_API_URL` | OpenAI 兼容端点 |
| `AGENT_LLM_API_KEY` | `$EDA_AI_API_KEY` | API key |
| `AGENT_LLM_MODEL` | `qwen-flash` | 模型名（支持原生 function calling） |
| `AGENT_LLM_MAX_TOKENS` | `2048` | 单次响应最大 token |
| `AGENT_LLM_TEMPERATURE` | `0.3` | 采样温度 |
| `CONTEXT_MAX_TURNS` | `12` | 超过该轮次触发压缩 |
| `CONTEXT_MAX_TOKENS` | `12000` | 估算 token 超过该值触发压缩 |
| `CONTEXT_KEEP_RECENT_TURNS` | `4` | 压缩时保留的最近轮数 |
| `MAX_TOOL_ITERATIONS` | `10` | 单轮对话最大工具循环次数 |
| `TOOL_RESULT_MAX_CHARS` | `2000` | 单条工具结果截断长度 |
| `SESSIONS_DIR` | `sessions` | 会话持久化目录 |

## 系统设计

### 架构图

```
┌────────────────────────────────────────────────────────────────┐
│                        CLI（REPL / 管道模式）                    │
│        /new /list /switch /rm /exit + 普通对话                   │
└──────────────────────────────┬─────────────────────────────────┘
                               │
┌──────────────────────────────▼─────────────────────────────────┐
│                        AgentRuntime（主循环）                   │
│   add_user → maybe_compress → LLM.chat(messages, tools)        │
│        → parse → 有 tool_calls ? 执行并回灌 : 返回最终答案       │
└───┬──────────────┬───────────────┬───────────────┬─────────────┘
    │              │               │               │
┌───▼─────┐  ┌─────▼────┐   ┌──────▼─────┐   ┌─────▼──────┐
│  LLM    │  │ Parser   │   │ ToolRegistry│   │  Session   │
│Client   │  │(Assistant│   │ (@tool +    │   │Manager     │
│(openai  │  │ Message) │   │ execute)    │   │(JSONL 持久)│
│ SDK)    │  │          │   │             │   │            │
└─────────┘  └──────────┘   │ builtin:    │   └─────┬──────┘
                            │ calc/search │         │
                            │ todo/weather│   ┌─────▼──────┐
                            └─────────────┘   │  Trace     │
                                              │ (JSONL)    │
                                              └────────────┘
```

### 组件职责

| 组件 | 职责 |
| --- | --- |
| `config.py` | 从环境变量构建 `Config`（支持 `.env`），无硬编码 key |
| `llm.py` | 封装 OpenAI 兼容 chat completions；网络/5xx 指数退避重试 3 次（0.5/1/2s），仍失败抛 `LLMError` |
| `tools.py` | `@tool` 装饰器 + `ToolRegistry`（register/get/list/to_openai_tools/execute）；参数校验与执行异常统一返回 `ToolResult{ok, output, error, duration_ms}` |
| `builtin_tools.py` | calculator（ast 白名单安全求值）、search（mock 知识库）、todo（会话级待办）、weather（city 哈希稳定 mock） |
| `parser.py` | 解析 LLM 输出：原生 `tool_calls` 主路径 + ```` ```json ```` / `<tool_call>` 文本回退路径；`[思考]` 标记提取 thinking；JSON 损坏返回 error 标记 |
| `context.py` | 完整消息历史；轮次/长度双阈值触发压缩；保留最近 N 轮 + LLM 摘要放最前；摘要失败降级截断；超长工具结果截断 |
| `session.py` | 独立会话（上下文 + 待办互不干扰）；uuid4 短 id；每会话一个 JSONL 追加落盘，可恢复 |
| `runtime.py` | 主循环 + 异常处理（LLM 失败友好提示 / 工具失败回灌 LLM / 解析失败重试一次 / 空输入提示） |
| `trace.py` | 每会话一个 `sessions/<id>.trace.jsonl`，记录 user_input / llm_request / tool_call / llm_response / error / context_compressed / final_answer |
| `cli.py` | 终端 REPL：显示 session id、模型、工具调用（耗时+结果摘要）、最终答案；错误红色；支持管道输入 |

### 主循环流程

```
run(user_input):
  1. context.add_user(user_input)                # 用户输入进 context，trace 记录
  2. loop（最多 MAX_TOOL_ITERATIONS=10 次）:
     a. 若轮次/长度超限 → 先压缩（摘要或截断）
     b. messages = [system_prompt] + context.history
     c. resp = llm.chat(messages, tools=registry.to_openai_tools())
     d. parsed = parser.parse(resp)
     e. 若 parsed.tool_calls 非空：
         逐条执行工具 → 结果转 role=tool 消息回灌 context → 继续循环
     f. 否则 parsed 即最终答案 → add_assistant → 返回
  3. 循环用尽 → 返回"已达到工具调用次数上限，请让用户补充信息"
```

### 工具注册机制

工具 = 普通函数 + `@tool(name, description, parameters)` 元信息：

```python
@tool(name="calculator", description="安全计算器…", parameters={...JSON Schema...})
def calculator(expr: str) -> ToolResult:
    ...
```

- `ToolRegistry.register()` 读取函数上的 `_tool_meta` 完成注册；
- `to_openai_tools()` 把元信息转换成 OpenAI function calling 的 `tools` 参数数组；
- `execute(name, args)` 先按 JSON Schema 校验参数（缺 required / 类型错 → `ok=False`），
  再执行；任何异常都被捕获为 `ok=False` 的 `ToolResult`，不会抛到主循环。

## Memory：召回时机与放置方式

> 核心考点：Agent 的"记忆"不是外部向量库，而是**每一轮把完整历史注入 context**。

### 什么进 context

| 内容 | 放置方式 |
| --- | --- |
| 用户输入 | `role=user` 消息 |
| 助手回答/工具调用意图 | `role=assistant` 消息（含 `tool_calls`，内容保留 `[思考]` 标记原始文本） |
| 工具结果 | `role=tool` 消息（按 `tool_call_id` 与 assistant 消息配对，超长自动截断） |
| 对话摘要 | `role=system` 消息，放在历史最前，内容前缀 `[摘要]` |
| 系统提示词 | 每次请求动态拼接在最前（角色 + 工具列表 + 使用规则） |

### 何时召回

**每轮全量注入**。主循环每次调用 LLM 时构造 `messages = [system_prompt] + context.history`，
把完整历史（含摘要、思考、工具结果）一次性送给模型——这就是"召回"。模型因此能
"记住"几轮之前记的待办、查过的天气。

### 何时压缩

触发条件（满足其一）：
- 对话轮次 > `CONTEXT_MAX_TURNS`（默认 12，user+assistant 算一轮）；
- 估算 token > `CONTEXT_MAX_TOKENS`（默认 12000，字符数/3 近似）。

### 压缩策略

1. 保留最近 `CONTEXT_KEEP_RECENT_TURNS`（默认 4）轮完整消息（含思考、工具结果）；
2. 更早的消息合并成一段文本，调用 LLM 生成"对话摘要"，prompt 要求保留：
   用户目标/需求、关键事实、已用工具与结果、未完成事项；
3. 摘要作为 `role=system` 消息放在最前（前缀 `[摘要]` 便于 trace 观测），
   被摘要的原始消息从历史移除；
4. **降级**：摘要调用失败时丢弃最老的一半消息，并保留一条摘要说明消息。

超长工具结果：单条 > `TOOL_RESULT_MAX_CHARS`（2000）时截断并附注"（结果过长已截断）"。

### todo：会话内结构化记忆

`todo` 工具的待办列表直接存放在 `Session.todo`（每条含 id/text/done），由 runtime 通过
contextvar 注入"当前会话"供工具读写。它独立于消息历史、随 session 一起 JSONL 持久化，
是一种**会话级结构化记忆**——适合需要精确增删改查的状态，而对话摘要只做
"关键事实保留"。追问（无论是否带工具）都依赖完整历史 + 压缩保留的关键事实，
无需特殊逻辑。

## 测试说明

- 单元测试全部使用 `MockLLM`（conftest.py 提供的可编程脚本式响应，按调用次数依次返回
  预设结果），**不调用真实 API**；
- `tests/integration_test.py` 为真实 API 冒烟测试，通过
  `@pytest.mark.skipif(not (AGENT_LLM_API_KEY or EDA_AI_API_KEY))` 在无 key 时自动跳过；
- 运行：`uv run pytest -q`。

覆盖点：calculator 正确性/除零/注入攻击拒绝、search 命中/未命中、todo 状态流转、
weather 稳定性、registry 格式与参数校验、parser 原生/回退/思考/损坏 JSON、
session 隔离与持久化 round-trip、context 压缩/降级/截断、runtime 的 9+ 主循环场景。

## 真实 API 演示示例

```bash
export AGENT_LLM_MODEL=qwen-flash
echo "帮我算 123*456 并把 写周报 记入待办" | uv run python -m miniagent
```

典型输出（工具轨迹 + 最终答案）：

```
[会话] 3f2a1b9c | 模型: qwen-flash
[工具] calculator({"expr": "123*456"}) → ok 2ms
  123*456 = 56088
[工具] todo({"action": "add", "item": "写周报"}) → ok 1ms
  已添加待办 #1：写周报
123*456 的结果是 56088。另外，我已把"写周报"记入你的待办列表。
```

## 演示录屏

`recordings/` 目录包含完整操作录屏（终端演示：测试 → 工具调用 → 跨轮追问 → 双会话隔离 → trace 日志）：

| 文件 | 格式 | 说明 |
| --- | --- | --- |
| `recordings/demo.mp4` | MP4 (H.264) | 通用视频，任何设备可直接播放 |
| `recordings/demo.webm` | WebM | 浏览器直接播放 |
| `recordings/demo.cast` | asciicast v3 | 原始录制，`asciinema play recordings/demo.cast` 回放 |
