# 2026年Agent技术笔试题 — 架构设计题答案

> 规则：5 个模块，每模块选一题回答。
> 选题：模块一 Q1 / 模块二 Q2 / 模块三 Q1 / 模块四 Q1 / 模块五 Q1

---

## 模块一：Context / Performance — Q1

**大模型面对第一轮长窗口或多模态输入时，first token 会显著变慢。有什么快速/低成本/用户体验也不差的方案？从 5-10 秒稳定压缩到 2 秒。**

### 先定位根因

first token 慢的本质是 **prefill（预填充）阶段**：模型要把整个 prompt（长历史、工具 schema、多模态 token）从头算一遍生成 KV cache，计算量与输入 token 数近似线性。多模态输入还要额外叠加**编码器耗时**（图像/音频 → token）。所以优化方向只有三个：**减少 prefill 量、让 prefill 变便宜、让用户感知不到慢**。

### 方案一：前缀缓存（KV Cache / Prompt Caching）——性价比最高

把**不变的内容放在 prompt 最前面**（系统提示词、工具定义、历史前缀），服务端缓存这部分 KV。命中后 prefill 几乎免费，TTFT 可降到几十毫秒级别。

- 关键工程点：**prompt 布局要"前静后动"**——系统提示 + 工具 schema + 历史放前面，本轮用户输入放最后。很多团队把工具定义放在用户消息后面，导致每次缓存全部失效，这是最常见的坑。
- 多模态同理：相同图片的视觉编码结果可缓存，重复引用同一张图不重新编码。
- 成本：命中部分按缓存价计费（通常 1/10 左右），**既快又便宜**，是唯一"双赢"的方案。
- 适用：长历史对话、固定工具集的 agent 场景，命中率可以做到 90%+。

### 方案二：prompt 瘦身——减少 prefill 量

- **工具 schema 压缩**：工具描述是常见的大头。精简 description、合并参数、去掉冗余字段；几十个工具时 schema 可能占几千 token。
- **历史摘要化**：把早期轮次压缩成摘要（见模块一 Q2 的压缩策略），只保留最近 N 轮原文。
- **检索式注入**：不把全部历史塞进去，按相关性检索 top-k 注入（RAG 思路用于对话历史）。
- 代价：摘要/检索有信息损失，需要权衡"快"和"准"。

### 方案三：多模态预提取——把图像变成文本

图像 token 数量级远大于文本（一张图几百到上千 token，且编码慢）。首轮交互前先做**降采样 / OCR / 视觉描述提取**，把"图"变成"图的文本摘要"进 prompt；用户需要细节时再按需传原图。音频先转写再进上下文。首轮 TTFT 可以降一个数量级。

### 方案四：流式输出 + 尽早渲染——让用户"感觉不到"慢

SSE 流式返回，首 token 一到就开始渲染，配合打字机效果。**感知延迟 ≠ TTFT**：5 秒的 TTFT 如果前 1 秒先渲染出"正在分析你的问题…"占位，体验远好于 4 秒静默后一次性输出。这是成本最低、见效最快的"体验优化"。

### 方案五：两阶段响应（先应答后干活）

先用小模型/缓存命中快速给出初步回应（"好的，我来查一下"），后台大模型继续完整处理，完成后流式补充。适合"用户问完就盯着屏幕"的场景，把等待变成对话节奏的一部分。

### 方案六：工程侧

- prefill 与 decode 分离部署（prefill 用高吞吐机器，避免互相挤占）；
- 长连接复用（HTTP/2、连接池），省掉握手和排队；
- 投机解码（小模型草稿 + 大模型验证）对 decode 提速明显，prefill 阶段配合草稿模型并行也有收益。

### 组合建议

| 场景 | 推荐组合 |
|---|---|
| 长历史对话 | 前缀缓存（前静后动布局）+ 历史摘要 + 流式渲染 |
| 多模态首轮 | 预提取文本化 + 前缀缓存 + 流式渲染 |
| 成本敏感 | 前缀缓存 + schema 压缩 + 摘要化 |
| 体验优先 | 流式渲染 + 两阶段响应 + 前缀缓存 |

**核心结论**：前缀缓存是"快 + 便宜"的唯一双赢解，但依赖 prompt 布局纪律；其余方案本质是"用信息损失或工程复杂度换速度"，按场景组合。5-10s → 2s 在多数场景下靠"缓存命中 + 流式渲染 + 输入瘦身"三者即可稳定达成。

---

## 模块二：Memory — Q2

**你理解的 Agent memory 经典框架是什么？它的发展趋势是什么，最头部的玩家在怎么做？**

### 一、经典框架：三层记忆模型 + 四个代表性实现

先建立统一视角：Agent memory 的经典框架可以抽象为**三层记忆**：

| 层级 | 内容 | 生命周期 | 召回方式 |
|---|---|---|---|
| 工作记忆（working） | 当前会话的对话、工具结果、思考 | 会话内 | 每轮全量注入 |
| 情景记忆（episodic） | 历史会话的事件、做过的事 | 跨会话 | 检索/摘要 |
| 语义记忆（semantic） | 用户偏好、身份、长期事实 | 跨会话 | 检索/主动注入 |

四个代表性实现（经典框架的四种范式）：

1. **MemGPT / Letta —— 虚拟上下文管理（换页范式）**
   把 LLM 上下文比作操作系统内存：core memory（常驻，类似寄存器） + archival memory（外部存储，类似磁盘）。模型通过**函数调用**自主读写记忆（self-editing memory），上下文不够时"换页"——把不重要的内容写回外部存储，把需要的调进来。核心思想：**记忆的调度权交给模型自己**。

2. **Mem0 —— 检索式 memory layer（抽取范式）**
   即插即用的记忆层：从对话中**自动抽取**事实（用户偏好、身份、任务状态），做去重、冲突消解、更新，存为向量 + 图结构，回答时检索注入。核心思想：**记忆是应用层自动维护的数据库**，模型无感。

3. **Zep —— 时间知识图谱（时序范式）**
   用 Graphiti 时序知识图谱存记忆：实体 + 关系 + 时间戳，支持"上周用户说过什么"这类**时间维度查询**，比纯向量检索多了因果和时间推理能力。

4. **Anthropic Agent Memory SDK —— 记忆工具（工具范式）**
   把记忆做成模型可调用的工具：`memory tool`（模型自主读写结构化记忆）+ `memory context`（系统自动检索相关记忆注入）。核心思想：**记忆是 agent 行为的一部分**，与工具调用同一套机制。

### 二、发展趋势

1. **从"向量检索"到"混合检索"**：纯 embedding top-k 丢实体关系和时序信息，主流框架都走向"语义向量 + 知识图谱 + 结构化事实"混合（Mem0、Zep 均已如此）。
2. **从"外挂系统"到"模型原生"**：记忆从应用层硬编码（RAG 注入）变成模型可自主调用的工具（memory tool），记忆的读写时机由模型决策——这是 2025 年以来最明显的范式转移。
3. **记忆分层精细化**：工作/情景/语义三层各配不同的召回时机与存储介质，而不是"一个向量库装所有"。
4. **遗忘与隐私成为一等公民**：记忆过期、冲突消解、用户可控删除（"忘掉关于 X 的一切"）成为产品能力而非事后补丁。
5. **标准化尝试**：MCP memory server 生态出现，记忆格式与接口在走向统一。
6. **长上下文与记忆的再平衡**：模型窗口涨到百万级后，"全量塞历史"依然不经济（成本、prefill 延迟），记忆系统的职责从"存不下"变成"**决定什么该放进上下文**"——这正好呼应模块一的性能问题。

### 三、头部玩家在怎么做（截至 2026-08 的事实）

**开源框架三巨头（从不同起点收敛到同一功能面）：**

- **Mem0（~63K stars，最活跃）**：检索式 memory layer，CRUD API + 可插拔向量库。2026-04 发布 V3 算法：single-pass ADD-only 抽取（单次 LLM 调用、记忆只累积）、entity linking（实体链接）、multi-signal 检索（语义 + BM25 + 实体匹配）、temporal reasoning（时间感知检索），LoCoMo 71.4→92.5、LongMemEval 67.8→94.4。
- **Letta / MemGPT（~24K stars）**：虚拟上下文管理范式。2026 年演进：Context Repositories（git 版本化的 memory 文件系统，多 subagent 并发写 memory 后 git merge 解决冲突——memory 从"工具"变成"可编程管理的仓库"）、Conversations API（多会话并发 + memory 跨会话共享）、Memory Models（memory-native RL 训练）。
- **Zep / Graphiti（~30K stars）**：bi-temporal 时间知识图谱——每个事实带有效性窗口，新信息矛盾时旧事实被 invalidate 而非删除，保留完整历史与 provenance；检索为 vector + BM25 + graph traversal 混合。论文（arXiv 2501.13956）DMR 94.8% vs MemGPT 93.4%，LongMemEval 最高 +18.5% 准确率、延迟 -90%。

**模型厂商原生方案（memory 平台化）：**

- **Anthropic（最"opinionated"）**：2025-09 发布 memory tool（`memory_20250818`）——模型原生训练的 6 个文件操作命令（view/create/str_replace/insert/delete/rename），client-side 执行，无向量库无知识图谱，纯文件系统隐喻；配套 context editing（工具结果清理 + 服务端 compaction）。立场："memory 就是文件"，强调可审计、可见。
- **OpenAI**：产品侧 ChatGPT 的 saved memories + dreaming（2025-04 引入后台自动合成记忆，2026-06 Dreaming V3 计算量降 ~5x 并覆盖 Free 用户）；API 侧无独立 memory tool，靠 Responses API 状态链 + 服务端 compaction（Assistants API 已于 2026-08-26 下线）；Agents SDK sandbox 把经验蒸馏成 `MEMORIES.md` 文件（progressive disclosure + recency 遗忘）。
- **Google Gemini**：走"长上下文 + 缓存"路线（1M+ 窗口 + implicit caching 默认开启 75% 折扣）；企业侧 Memory Bank 提供 LLM 驱动的 memory 生成/整合 + TTL 自动过期（遗忘机制）。

**生态层：** MCP memory server 已成事实标准接口（官方 server-memory 周下载 10 万+，Mem0/Graphiti/Redis 均提供 MCP 接口；Redis 2026 新发 Agent Memory Server）。

### 四、我的判断

1. **三条路线收敛**：Mem0（检索式抽取）、Letta（分层虚拟上下文）、Zep（时间知识图谱）从不同起点收敛到"混合检索 + 结构化 + 时间感知"——纯向量检索被普遍认为不够（无时间概念、无关系建模），图结构 memory 是 2025-2026 的前沿。
2. **记忆所有权从应用层向模型层转移**：Anthropic 让模型用工具读写记忆、OpenAI dreaming 后台自动合成、Letta 训练 memory-native 模型——模型负责"何时记、何时取"的决策，系统负责存储与召回。
3. **长上下文 ≠ 记忆**：MemoryArena 基准显示 LoCoMo 接近满分的模型在 agentic 任务只有 40-60%——被动召回不等于主动决策相关记忆，"上下文饱和"质疑了纯长上下文路线。
4. **两大未解短板**：遗忘/隐私（privacy-compliant forgetting 是公认开放问题，各家用 TTL/redact/recency 各搞一套）与统一评测（80+ 基准无标准，厂商自报分数互相矛盾）。
5. **工程建议**：先按三层模型设计，语义记忆用"结构化事实 + 向量混合存储"，召回时机遵循"每轮注入工作记忆、按需检索情景/语义记忆"（详见 vibe coding 部分 README 的 memory 设计）。

---

## 模块三：Task — Q1

**对于长程任务，大模型执行一段时间可能会忘掉目标，你知道哪些解决方案，有什么优缺？**

### 问题本质

长程任务中目标遗忘有三个来源：**注意力漂移**（中间步骤的细节淹没目标）、**上下文挤压**（早期目标被后续内容挤出有效窗口）、**状态丢失**（进度没有外部化，模型只能靠记忆）。解决方案都围绕"把目标与进度外部化 + 周期性重锚定"。

### 方案对比

| 方案 | 机制 | 优点 | 缺点 |
|---|---|---|---|
| **1. 目标锚定（goal anchoring）** | 目标写成独立消息/文件，每 N 步或每次工具调用后重读（re-read 技术） | 实现最简单、效果立竿见影 | 占用上下文；重读频率难定（太频繁浪费、太少失效） |
| **2. Plan 外置 + 进度跟踪** | 计划写成结构化任务清单文件，每完成一步就勾选更新，模型每轮读取 | 目标+进度都在外部，上下文只放当前步；可审计、可中断恢复 | 需要维护 plan 与执行的一致性；plan 本身可能过时需重规划 |
| **3. Checkpoint 摘要** | 每 N 步把已完成工作压缩成进度摘要，替换原始中间步骤 | 控制上下文增长（与模块一压缩同源）；保留关键决策 | 摘要丢细节，后续步骤可能需要被摘要掉的中间结果 |
| **4. 自我反思（Reflexion 式）** | 定期让模型回顾"目标是什么 / 做了什么 / 偏差在哪"，输出修正后的下一步 | 主动纠偏，能发现隐性漂移 | 额外 LLM 调用成本；反思质量依赖模型能力 |
| **5. 子任务分解 + 子 agent** | 长任务拆子任务，子 agent 只负责一段，主 agent 持有全局目标 | 隔离注意力，单 agent 上下文干净 | 协调与上下文传递开销；子 agent 结果质量不可控 |
| **6. 外部编排器（状态机）** | 目标、状态、下一步由外部代码管理，LLM 只做单步决策 | 最可靠，目标永不丢失 | 灵活性下降，复杂任务难以穷举状态 |
| **7. 记忆工具化** | 目标与进度做成 memory tool，模型随时读写 | 与 memory 体系统一，模型自主管理 | 依赖模型"记得去读"的自觉性 |

### 推荐组合（工程实践）

**目标锚定 + Plan 外置 + Checkpoint 摘要 + 定期反思**：

1. 任务开始：目标写入 plan 文件（含验收标准）；
2. 每步执行：读取 plan → 执行 → 更新进度勾选；
3. 每 N 步：把已完成部分压缩为进度摘要（替换原文）；
4. 每 M 步或遇到困难：触发一次反思（对照目标检查偏差）；
5. 外部兜底：步骤数/时间超限时，由 runtime 强制重读目标。

要点：**目标与进度必须外部化**（文件/数据库），不能只靠模型上下文里的"记忆"——这是所有方案有效性的共同前提。

---

## 模块四：Tool / Session Runtime — Q1

**Agent 工具有同步和异步两类。异步工具不能让用户一直等，但结果依然重要。你会如何设计异步工具执行和完成通知？**

### 设计目标

- 用户不被阻塞：提交后立即得到反馈；
- 结果不丢失：完成事件可靠到达并进入对话上下文；
- 状态可观测：用户随时能查任务进度；
- 与对话流正确衔接：完成事件与用户消息不冲突（呼应 Q2 的 busy 处理）。

### 一、任务抽象：一切异步操作都是 Job

工具调用不直接返回结果，而是返回：

```json
{
  "job_id": "job_8f3a2c",
  "status": "pending",        // pending → running → succeeded / failed / cancelled
  "progress": 0.0,
  "message": "任务已提交，正在执行"
}
```

统一 Job 状态机：`pending → running → succeeded/failed/cancelled`，带进度与错误信息。Job 元数据（创建时间、超时、重试次数）由 runtime 管理。

### 二、结果获取：三种通知通道

| 通道 | 机制 | 适用 | 优缺点 |
|---|---|---|---|
| **轮询** | 客户端定时查 job 状态 | 低频、简单场景 | 实现最简单；浪费请求、延迟高 |
| **回调/Webhook** | 任务完成时服务端主动 POST 到回调地址 | 服务端到服务端 | 需要回调端点与鉴权；失败需重试 |
| **事件流（SSE/WebSocket）** | 服务端推送完成事件 | 实时对话场景 | 体验最好；连接管理成本 |

对话型 Agent 推荐 **SSE/WebSocket 推送 + 轮询兜底**：完成事件到达时，客户端提示"任务已完成"，同时事件作为一条 tool 结果消息进入 session 上下文。

### 三、完成通知与对话的衔接（关键设计）

异步结果最终要"回到对话里"，两种路径：

1. **主动推送**：完成事件到达 → runtime 把结果作为 tool 消息注入 session 上下文 → 触发一次 LLM 调用生成"任务已完成，结果如下…"的主动消息推给用户。
2. **被动合并**：用户下次发消息时，runtime 先检查该 session 是否有未消费的完成结果，**先注入结果再处理新消息**，让模型基于最新状态回答。

### 四、可靠性设计

- **结果持久化**：Job 结果落盘/数据库，job_id 可随时查询，进程重启不丢；
- **超时与重试**：任务超时标记 failed 并通知；可重试任务按指数退避重试；
- **结果 TTL**：过期结果清理，避免存储膨胀；
- **幂等**：回调/推送至少一次语义，消费端按 job_id 去重；
- **取消**：用户可取消任务，取消后状态机迁移并通知。

### 五、与 busy 状态的协同

异步完成事件到达时若 session 正忙（正在处理用户消息），事件**进入队列串行处理**，不打断当前执行（详见模块四 Q2）。核心原则：**一个 session 同一时刻只有一个执行者，事件与消息统一排队**。

---

## 模块五：Agent Runtime 架构对比 — Q1

**Claude Code 的工具输出方式和国内 GLM / 豆包等 OpenAI-compatible function calling 有什么不同？他们各自这样设计的优缺点是什么？**

### 两种范式的本质差异

| 维度 | Claude Code（Anthropic 系） | OpenAI function calling（GLM/豆包等兼容） |
|---|---|---|
| 输出形态 | 工具调用是**文本流的一部分**：`<invoke name="tool"><parameter name="x">值</parameter></invoke>` 标签混排在自然语言中 | 结构化字段：assistant message 携带独立 `tool_calls` 数组，参数是 JSON，`finish_reason=tool_calls` |
| 参数校验 | 无强制 schema 校验，靠模型自觉 | 按 JSON Schema 严格定义，服务端可校验 |
| 流式 | 边生成边解析，天然流式友好 | 流式时 tool_calls 按 delta 增量拼接，客户端要自己组装 |
| 并行调用 | 弱（文本流中多个标签，解析与执行顺序依赖实现） | 原生支持（一个 message 多个 tool_calls 并行执行） |
| 可读性 | 人眼可读、可审计、可复制 | API 层 JSON，用户不可见 |
| 生态 | Anthropic 系 | 事实标准，所有 OpenAI 兼容服务一致 |

### Claude Code 文本标签式：优点与代价

**优点**：
1. **可读可审计**：工具调用与思考、解释混排在同一输出流，人能看到"为什么调这个工具"，调试和审查成本低；
2. **流式友好**：文本流边生成边解析，首 token 到即可渲染，体验连贯；
3. **表达自由**：参数可以携带大段内容（长代码、长文本），不受 JSON 转义和 schema 约束；
4. **模型负担小**：不需要严格对齐 schema，生成失败率低。

**缺点**：
1. **解析脆弱**：标签格式错误、嵌套、转义、参数内容含特殊字符时解析易出错；
2. **无类型保障**：参数类型错误只能运行时发现，工具侧要自己防御；
3. **并行调用弱**：多工具并行需要额外协议约定；
4. **下游成本**：每个工具实现方都要自己写解析器。

### OpenAI function calling：优点与代价

**优点**：
1. **严格可靠**：schema 定义 + 服务端校验，参数错误率低，解析零歧义；
2. **并行原生**：一次返回多个 tool_calls，天然支持并行执行（对多工具 agent 是刚需）；
3. **生态标准**：GLM、豆包、DeepSeek、Qwen 等全部兼容，一套代码到处跑，工具定义可复用；
4. **集成简单**：下游 SDK 直接消费结构化字段，无需自研解析。

**缺点**：
1. **不可读**：工具调用藏在 API 结构里，用户看不到"模型在想什么"，审查体验差；
2. **流式复杂**：delta 增量拼接、index 对齐，客户端实现繁琐；
3. **schema 约束反噬**：参数复杂时模型容易生成非法 JSON（嵌套深、转义错），反而提高失败率；
4. **表达受限**：大段内容塞进 JSON 参数有转义与长度问题。

### 趋势与工程建议

- 两边在互相靠拢：Anthropic 也提供结构化 `tool_use` 字段（API 层结构化 + 文本流可读），OpenAI 系也在改善流式体验；
- 国内模型（GLM/豆包）基本全兼容 OpenAI 格式，生态红利明显；
- **工程建议**：对外用 OpenAI 兼容格式（生态、并行、可靠），对内保留"文本流 + 结构化"双通道——结构化字段驱动执行，文本流驱动 UI 渲染与审计。这也是本笔试题 vibe coding 实现中 parser 同时支持两种格式的原因。

---

## 附：模块二事实来源

- Mem0: https://github.com/mem0ai/mem0 ；https://docs.mem0.ai/changelog/sdk
- Letta: https://github.com/letta-ai/letta ；https://www.letta.com/blog/context-repositories/ ；https://www.letta.com/blog/context-constitution/
- Zep/Graphiti: https://github.com/getzep/graphiti ；https://arxiv.org/abs/2501.13956
- Anthropic memory tool: https://platform.claude.com/docs/en/agents-and-tools/tool-use/memory-tool ；https://www.anthropic.com/news/claude-sonnet-4-5
- OpenAI dreaming: https://openai.com/index/chatgpt-memory-dreaming/ ；https://openai.github.io/openai-agents-python/sandbox/memory/
- Gemini caching / Memory Bank: https://developers.googleblog.com/en/gemini-2-5-models-now-support-implicit-caching/ ；https://docs.cloud.google.com/gemini-enterprise-agent-platform/scale/memory-bank
- MCP memory: https://www.npmjs.com/package/@modelcontextprotocol/server-memory ；https://redis.github.io/agent-memory-server/
- 评测与趋势: https://arxiv.org/html/2603.07670 （MemoryArena）；https://tobias-weiss.org/research/agent-memory-extended-survey/ ；https://arxiv.org/abs/2512.13564