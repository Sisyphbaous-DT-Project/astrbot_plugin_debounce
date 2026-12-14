# AstrBot 消息防抖插件

> ⚠️ **注意：本插件仅支持 AstrBot 4.11+ 版本使用**
>
<div align="center">

[![GitHub stars](https://img.shields.io/github/stars/advent259141/astrbot_plugin_debounce?style=flat-square)](https://github.com/yourusername/astrbot_plugin_debounce)
[![GitHub license](https://img.shields.io/github/license/advent259141/astrbot_plugin_debounce?style=flat-square)](LICENSE)
[![AstrBot](https://img.shields.io/badge/AstrBot-v4.11+-blue?style=flat-square)](https://github.com/AstrBotdevs/AstrBot)

**兼顾句子完整性防抖与私聊新消息抢占，按顺序合并连续补充内容**

</div>

---

## 📖 简介

在实际使用聊天机器人时，用户经常会分多次发送一句话：

```
用户: 如果明天不下雨
用户: 我们去爬山吧
```

传统的聊天机器人会分别处理这两句话，导致：
- ❌ 第一句话语义不完整，LLM 回复质量差
- ❌ 浪费 API 调用次数和费用
- ❌ 用户体验不佳

本插件提供两套可以独立启用的机制：

- `sentence_debounce_enabled`：通过训练后的 BERT 模型判断单条消息是否完整；不完整时等待后续补充，多条内容合并后直接发送，或在等待超时后兜底发送。
- `cancel_on_new_message`：回复尚未最终发送时，合并同一用户继续补充的纯文字；符合条件的私聊还会请求停止旧 Agent，并重新生成一条完整回复。

两套机制可以同时使用，也可以关闭模型等待、只保留新消息抢占与合并，实现：

- ✅ 智能防抖，自动合并未完成的消息
- ✅ 私聊新消息到达时及时作废尚未发送的旧回复
- ✅ 减少 LLM 调用次数，节省成本
- ✅ 提升对话质量和用户体验

---

## 🚀 功能特性

- **智能判断**：基于 BERT 模型，准确识别中文句子是否完整
- **私聊抢占**：普通纯文字私聊继续补充时，作废旧回复，并在支持的 AstrBot 上请求协作式停止旧 Agent
- **不限条数合并**：同一防抖窗口中的连续补充按到达顺序合并重答
- **群聊隔离**：群聊按发送者分别维护状态，不调用整个群会话的 stop
- **独立开关**：可关闭模型判断和等待，只使用新消息取消旧回复功能
- **双模型支持**：提供 Small（快速）和 Normal（精准）两种模型
- **自动下载**：首次使用时自动从 ModelScope 下载模型
- **灵活配置**：可调节判断阈值、超时时间等参数
- **零感知**：静默工作，不打扰用户
- **低开销**：使用 ONNX 推理，CPU 友好

---

## 📦 安装

### 方法一：通过 AstrBot 插件市场（推荐）

1. 打开 AstrBot WebUI
2. 进入「插件管理」
3. 搜索「消息防抖」
4. 点击「安装」

### 方法二：手动安装

```bash
cd AstrBot/data/plugins
git clone https://github.com/yourusername/astrbot_plugin_debounce.git
```

然后在 AstrBot WebUI 中重载插件列表。

---

## ⚙️ 配置说明

| 配置项 | 类型 | 默认值 | 说明 |
|--------|------|--------|------|
| `model_type` | 选择 | `small` | 模型类型：`small`（轻量快速）/ `normal`（精准度高） |
| `send_threshold` | 浮点 | `0.5` | 完整性判断阈值（0-1），越高越严格 |
| `timeout_seconds` | 整数 | `30` | 超时自动发送时间（秒），设为 0 禁用 |
| `enabled` | 布尔 | `true` | 插件总开关，关闭后所有功能都不生效 |
| `sentence_debounce_enabled` | 布尔 | `true` | 是否启用句子完整性判断、等待、缓存和超时发送 |
| `usage_scope` | 选择 | `both` | 使用场景：`both` / `group` / `private` |
| `cancel_on_new_message` | 布尔 | `true` | 私聊纯文字新消息会在旧回复发送前请求停止旧 Agent 并合并重答；群聊保持 token 级丢弃 |
| `qq_bypass_user_ids` | 列表 | `[]` | 群聊中跳过防抖的 QQ 号列表（这些 QQ 号触发机器人后不缓存/不合并/不阻止） |

### 配置示例

```json
{
  "model_type": "small",
  "send_threshold": 0.6,
  "timeout_seconds": 30,
  "enabled": true,
  "sentence_debounce_enabled": true,
  "usage_scope": "both",
  "cancel_on_new_message": true,
  "qq_bypass_user_ids": ["123456789"]
}
```

只关闭句子完整性防抖、但保留“新消息取消旧回复”：

```json
{
  "enabled": true,
  "sentence_debounce_enabled": false,
  "cancel_on_new_message": true
}
```

---

## 💡 使用示例

### 场景 1：分段输入

```
用户: 如果明天不下雨
      ↓ 插件判断：未完整，等待...

用户: 我们去爬山吧
      ↓ 插件判断：完整，发送给 LLM

LLM:  好的！如果明天天气好，我们可以一起去爬山~
```

### 场景 2：私聊回复期间继续补充（启用 cancel_on_new_message）

```
用户: 明天我们去爬山吧
      ↓ 发送给 LLM
      ⏳ LLM 正在思考中...

用户: 顺便带上野餐垫
      ↓ 先作废尚未发送的旧回复，并请求 AstrBot 协作式停止旧 Agent
      ↓ 合并为“明天我们去爬山吧 顺便带上野餐垫”，重新发送给 LLM

LLM:  好的！明天天气好的话，我们去爬山，也可以带上野餐垫~
```

私聊硬抢占只处理已经被 AstrBot 正常唤醒的普通纯文字消息。群聊不会调用整个会话的 stop：同一群友继续补充时，只会将旧 token 对应的最终输出标记为不发送，再按顺序合并重答；其他群友使用自己的防抖窗口。

```
A: 如果明天不下雨我们去爬山吧
      ↓ 发送给 LLM，等待回复中...

A: 顺便带上野餐垫
      ↓ A 的旧最终输出被标记为不发送，但不会停止整个群会话
      ↓ 后续使用 A 自己的合并内容重新回答

B: 我也问一句
      ↓ 进入 B 自己的防抖窗口
      ✅ 不作废 A 的回复，不合并 A 的缓存
```

### 场景 3：超时处理

```
用户: 虽然今天很累
      ↓ 等待 30 秒...

      ↓ 超时，自动发送

LLM:  虽然今天很累，但还是要注意休息哦！
```

---

## 🔧 模型说明

插件提供两种模型，均托管在 [ModelScope](https://modelscope.cn/)：

| 模型 | 大小 | 速度 | 准确率 | 推荐场景 |
|------|------|------|--------|---------|
| **Small** | ~10MB | ⚡⚡⚡ | ~90% | 日常使用，CPU 环境 |
| **Normal** | ~100MB | ⚡⚡ | ~95% | 高准确度需求 |

### 模型仓库

- Small: [advent259141/astrbot_debouncer_small](https://modelscope.cn/models/advent259141/astrbot_debouncer_small)
- Normal: [advent259141/astrbot_debouncer_normal](https://modelscope.cn/models/advent259141/astrbot_debouncer_normal)

首次使用会自动下载，无需手动操作。

---

## 📊 训练数据

模型基于以下类型的中文句子训练：

| 标签 | 说明 | 示例 |
|------|------|------|
| **0 (WAIT)** | 句子未完整 | `"如果明天不下雨"` |
| **1 (SEND)** | 句子已完整 | `"如果明天不下雨我们去爬山"` |

涵盖常见的复句结构：
- 条件句：`如果...`、`假如...`
- 转折句：`虽然...`、`尽管...`
- 因果句：`因为...`、`由于...`
- 递进句：`其实...`、`也就是说...`

---

## 🐛 调试

开启调试模式后，日志会输出详细信息：

```
完整概率: 0.23 | 判定: 等待
[Debounce] 多条消息合并直接发送（跳过判断）: 如果明天不下雨 我们去爬山
[Debounce] 私聊请求已作废: key=<unified_msg_origin>, token=<request_token>
[Debounce] 请求停止旧私聊 Agent: key=<unified_msg_origin>, token=<request_token>, stopped=1, retry=False
```

---

## ❓ 常见问题

### Q1: 插件会拦截其他插件的 LLM 调用吗？

**A**: 不会。插件只拦截用户发送消息触发的 LLM 请求，其他插件通过 `context.llm_generate()` 直接调用 LLM 不受影响。

### Q2: 模型下载失败怎么办？

**A**:
1. 检查网络连接
2. 手动下载模型，并在 AstrBot 分配给本插件的数据目录中按下列结构放置：
   - `models/<model_type>/model.onnx`
   - `models/<model_type>/tokenizer/`
3. 或切换到 `small` 模型（体积更小）

### Q3: 如何调整判断的严格程度？

**A**: 修改 `send_threshold`：
- 值越大越严格（需要更高的完整概率）
- 建议范围：0.8 - 0.9

### Q4: 插件会影响性能吗？

**A**: 影响极小。ONNX 推理在 CPU 上耗时 < 10ms，可忽略不计。

### Q5: 什么是"取消回复"功能？

**A**: 当同一用户在旧回复最终发出前继续发送消息时：

- **启用时**：已经正常唤醒的普通纯文字私聊会先作废旧 token，再请求协作式停止旧 Agent，并将连续内容合并重答；群聊只丢弃同一发送者的旧最终输出，不调用整个群会话的 stop。
- **禁用时**：不主动取消旧回复，后续消息按 AstrBot 的 session lock 自然排队；若句子完整性防抖仍开启，未完整消息仍可能按原规则等待和合并。

建议保持启用，以获得更好的对话体验。

---

## 🔄 取消消息机制详解

当启用 `cancel_on_new_message` 时，插件会在 LLM 处理期间检测新消息，并智能取消过时的回复。AstrBot 4.18.2+ 的普通纯文字私聊会在 follow-up 捕获前请求停止旧 Agent；该抢占仅处理原本已被 AstrBot 唤醒、即将进入默认 Agent 的私聊，不能绕过私聊唤醒前缀。不支持该停止入口的旧版本会安全退回到 token 级响应丢弃。

### 核心钩子

| 钩子 | 执行时机 | 作用 |
|------|----------|------|
| `event_message_type(PRIVATE_MESSAGE)` | 默认 Agent 与 follow-up 捕获之前 | 仅对已被 AstrBot 正常唤醒的普通纯文字私聊抢占旧请求、请求 AstrBot stop，并清理斜杠命令前的缓存 |
| `on_waiting_llm_request` | session lock **之前** | 检测新消息到达；精确标记旧 LLM 请求 token 需丢弃；管理等待锁的消息队列 |
| `on_llm_request` | session lock **之后** | 记录请求 token；启用 `sentence_debounce_enabled` 时执行 BERT 完整性判断并管理缓冲区 |
| `on_llm_response` | LLM 响应返回后 | 高优先级清空作废响应，避免后续响应插件记录中断文本 |
| `on_agent_done` / 低优先级响应回退 | Agent 完成后 | 再次清空作废的私聊响应；事件宿主的保存层按本轮和实际送达状态排除未展示回复，旧宿主保留响应末尾回退逻辑 |
| `on_decorating_result` / `after_message_sent` | 其他输出插件处理后 / 最终发送后 | 在发送前再次拦截作废结果；流式已完成或工具已直发同一文本时就地收尾，其余正常结果在最终发送后释放状态和 buffer |

### Request Token 级丢弃

当前实现不再使用粗粒度的 `session_id` 级丢弃标记，而是先计算防抖 key，再为每一次真正放行给 LLM 的请求生成唯一 token。私聊的防抖 key 是 `unified_msg_origin`；群聊的防抖 key 是 `session_id + sender_id`，也就是群内按发送者独立防抖。

```
token = "{debounce_key}:{msg_id}:{seq}"
```

- `pending_llm_request_tokens`：记录每个防抖 key 当前从生成到最终发送都仍活跃的 token。
- `discard_llm_request_tokens`：记录需要丢弃响应的具体 token。
- `private_request_states`：仅私聊使用，保存 token、旧事件、请求、已观察响应、阶段和抢占状态，覆盖 Agent 生成到最终发送的窗口。

当 `cancel_on_new_message=true` 且同一防抖 key 已有 pending token 时，新消息会把**旧 token**加入 `discard_llm_request_tokens`，而不会标记"这个 session 的下一条回复"。已正常唤醒的普通纯文字私聊还会先请求 AstrBot stop；旧响应、Agent 收尾、结果装饰和发送前检查都只处理命中的 token。其他群友或后续请求的 token 不会误杀。

在群聊中，普通群友之间互不干扰：A 的回复还在生成时，A 继续补充只会按 A 的 token 丢弃旧最终响应并合并重答；插件不会调用同一群会话的全局 stop。B 插话只进入 B 自己的防抖窗口，不会截断或合并 A 的内容。`qq_bypass_user_ids` 命中的白名单用户除外，白名单消息不会触发截断、缓存或合并。

`sentence_debounce_enabled` 只控制句子完整性判断、等待、缓存和超时伪造事件。关闭它时，普通当前消息不会再因为完整性判断被等待或拦截；`cancel_on_new_message` 仍然按同一防抖 key 保持原有覆盖逻辑，包括取消仍在等待 session lock 的旧消息、标记旧请求 token，并在旧响应返回时丢弃旧回复。

### 关键时序

```
同一群友消息1: "你好"
  → on_llm_request 判断完整，生成 token_A，放行 LLM

同一群友消息2: "在吗"（LLM 还在处理消息1）
  → on_waiting_llm_request:
       cancel_on_new_message=true  → 将 token_A 加入 discard
       cancel_on_new_message=false → 不丢弃，等待 AstrBot session lock 自然排队

其他群友消息3: "我也问一句"
  → 使用另一个 debounce_key，不会命中 token_A

消息1 的响应返回
  → on_llm_response:
       token 命中 discard → 清空 completion_text / result_chain / reasoning / tools
       token 未命中      → 正常返回
```

### `cancel_on_new_message` 开关行为

- **`true`（默认）**：
  - 同一防抖 key 的新消息到达时，取消前一个正在等待 session lock 的消息，并将其合并到新消息的 buffer。
  - 已正常唤醒的普通纯文字私聊会在 follow-up 前将旧请求标记为 discard，并在支持的 AstrBot 上请求停止旧 Agent；无唤醒前缀的私聊不会仅因本插件而截断旧回复。被抢占且未展示的助手回复不会进入后续有效对话记忆；真实用户消息、已执行的工具调用与结果、已经发送的回复及原始事件日志都会保留。
  - 群聊里普通群友按发送者独立防抖，跨用户插话不会截断旧回复，也不会合并上下文；群聊不会使用全会话 stop，白名单用户不会参与这套逻辑。
  - 图片、语音、文件、引用、空文本、主动/定时/Live 事件不进入私聊硬抢占。斜杠命令不触发抢占，并会清空命令前缓存。
  - 平台 `event.send()` 已经开始或流式内容已经送出后无法撤回；非流式私聊会额外在发送前检查一次作废 token。
  - 流式已经结束，或 `send_message_to_user` 已向当前会话直发与最终结果相同的纯文本时，插件会按“已经发送”释放 token 和 buffer，避免核心跳过重复发送后遗留状态。
  - 异常的 `STREAMING_RESULT` 若没有 `async_stream`，AstrBot 会在调用装饰钩子前直接跳过；该非正常路径只能依靠长期兜底清理，不属于当前服务器关闭流式回复时的主路径。
- **`false`**：
  - 不取消前一个正在等待 session lock 的消息。
  - 不因为 pending LLM 强制合并后续消息。
  - 后续消息按 AstrBot session lock 自然排队处理。
  - 同一用户连续发送的**未完整消息**仍会合并（依赖 `waiting_sessions`，与 cancel 开关无关）。

### 状态管理

| 状态集合 | 类型 | 作用 |
|----------|------|------|
| `buffers` | `Dict[debounce_key, MessageBuffer]` | 存储未完成、待合并或等待最终发送确认的消息 |
| `waiting_sessions` | `Set[debounce_key]` | 标记正在等待更多消息的防抖 key |
| `waiting_msg_ids` | `Dict[debounce_key, msg_id]` | 记录仍在等待 session lock 的最新消息 |
| `should_cancel_msg_ids` | `Set[msg_id]` | 记录获得锁后应缓存并停止的旧排队消息 |
| `pending_llm_sessions` | `Set[debounce_key]` | 记录正在处理 LLM 的防抖 key |
| `pending_llm_request_tokens` | `Dict[debounce_key, token]` | 记录从 Agent 生成到最终发送仍活跃的最新请求 token |
| `private_request_states` | `Dict[token, PrivateRequestState]` | 保存私聊请求的事件、请求、响应、阶段及抢占状态 |
| `_history_states` | `Dict[token, HistoryRequestState]` | 绑定请求身份、初始用户锚、抢占及实际发送状态，仅排除未展示的助手回复 |
| `discard_llm_request_tokens` | `Set[token]` | 需要丢弃响应的具体 token |
| `monitor_tasks` | `Dict[debounce_key, Task]` | 超时监控任务 |
| `skip_debounce_msg_ids` | `Set[msg_id]` | 跳过防抖的伪造消息 ID |
| 各 `*_timestamps` | `Dict[state_key, timestamp]` | 为异常路径遗留标记提供长期兜底清理 |

### QQ 白名单

`qq_bypass_user_ids` 只在以下 QQ 平台的群聊中生效：

- `aiocqhttp`
- `qq_official`
- `qq_official_webhook`
- `onebot`
- `napcat`
- `qq`

白名单用户不是"每句话都强制唤醒机器人"，而是：当 AstrBot 已经判定需要回复（已进入 LLM 流程）时，防抖插件不再缓存、合并、阻止或清空该消息。

---

## 1.1.2（2026-12-14）

- 修复被防抖抢占、实际未展示的旧回复仍进入后续模型记忆的问题；现在仅将本轮未展示的 assistant 标记为不进入有效历史，用户消息、工具调用与结果以及原始事件仍保留。
- 已发送回复保持原生历史；同一回合的不同回复分别记录送达，OneBot 11 流式、WebChat 流式或 OutputPro 分段被抢占时保留可确认送达的正文。WebChat 以宿主回应队列接收为准，思考展示不混入防抖补写的正文。
- 事件宿主保存用户输入后，从待合并缓冲中移除该请求已提交的批次，避免下一轮提示重复包含旧输入。
- 按 UMO 和发送者隔离请求；群聊和私聊在整轮可见回复确认送达后释放请求和历史引用，合并发送等整批回执。后台定期回收过期记录。
- 卸载停止接收新请求，并让已抢占的在途发送和保存收尾。

## 🤝 贡献

欢迎提交 Issue 和 Pull Request！



## 📄 许可证

[Apache License 2.0](LICENSE)



**如果这个插件对你有帮助，欢迎给个 ⭐ Star！**

</div>




