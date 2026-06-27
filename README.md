# AstrBot 消息防抖插件

> ⚠️ **注意：本插件仅支持 AstrBot 4.11+ 版本使用**
>
<div align="center">

[![GitHub stars](https://img.shields.io/github/stars/advent259141/astrbot_plugin_debounce?style=flat-square)](https://github.com/yourusername/astrbot_plugin_debounce)
[![GitHub license](https://img.shields.io/github/license/advent259141/astrbot_plugin_debounce?style=flat-square)](LICENSE)
[![AstrBot](https://img.shields.io/badge/AstrBot-v4.11+-blue?style=flat-square)](https://github.com/AstrBotdevs/AstrBot)

**使用 BERT 模型智能判断用户是否说完一句话，减少不必要的 LLM 调用**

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

本插件通过训练的 BERT 模型**实时判断句子完整性**，只在用户说完整句话后才发送给 LLM，实现：
- ✅ 智能防抖，自动合并未完成的消息
- ✅ 减少 LLM 调用次数，节省成本
- ✅ 提升对话质量和用户体验

---

## 🚀 功能特性

- **智能判断**：基于 BERT 模型，准确识别中文句子是否完整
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
| `cancel_on_new_message` | 布尔 | `true` | LLM 回复前收到同一用户新消息时取消/覆盖旧回复 |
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

### 场景 2：等待回复时继续补充（启用 cancel_on_new_message）

```
A: 如果明天不下雨
      ↓ 判断：未完整，缓存

A: 我们去爬山吧
      ↓ 判断：完整，发送给 LLM
      ⏳ LLM 正在思考中...

A: 顺便带上野餐垫
      ↓ 检测到：同一群友在等待回复时继续补充
      ❌ 截断 A 的旧 LLM 回复
      ✅ 合并 A 的缓存内容与新消息，重新发送给 LLM

LLM:  好的！明天天气好的话，我们去爬山，也可以带上野餐垫~
```

同一群里的其他普通群友会使用自己的防抖窗口，不会截断或合并 A 的消息：

```
A: 如果明天不下雨我们去爬山吧
      ↓ 发送给 LLM，等待回复中...

B: 顺便带上野餐垫
      ↓ 进入 B 自己的防抖窗口
      ✅ 不截断 A 的回复，不合并 A 的缓存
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
[防抖] 文本: '如果明天不下雨' | 完整概率: 0.2341 | 判定: 等待
[防抖] 文本: '如果明天不下雨 我们去爬山' | 完整概率: 0.8762 | 判定: 发送
[防抖] 完整发送: 如果明天不下雨 我们去爬山
```

---

## ❓ 常见问题

### Q1: 插件会拦截其他插件的 LLM 调用吗？

**A**: 不会。插件只拦截用户发送消息触发的 LLM 请求，其他插件通过 `context.llm_generate()` 直接调用 LLM 不受影响。

### Q2: 模型下载失败怎么办？

**A**:
1. 检查网络连接
2. 手动下载模型文件放入 `models/` 目录
3. 或切换到 `small` 模型（体积更小）

### Q3: 如何调整判断的严格程度？

**A**: 修改 `send_threshold`：
- 值越大越严格（需要更高的完整概率）
- 建议范围：0.8 - 0.9

### Q4: 插件会影响性能吗？

**A**: 影响极小。ONNX 推理在 CPU 上耗时 < 10ms，可忽略不计。

### Q5: 什么是"取消回复"功能？

**A**: 当用户在等待 LLM 回复时又发送新消息，插件会：
- **启用时**：自动取消当前 LLM 回复，合并新消息后重新发送
- **禁用时**：不取消回复，新消息会作为独立消息处理

建议保持启用，以获得更好的对话体验。

---

## 🔄 取消消息机制详解

当启用 `cancel_on_new_message` 时，插件会在 LLM 处理期间检测新消息，并智能取消过时的回复。

### 核心钩子

| 钩子 | 执行时机 | 作用 |
|------|----------|------|
| `on_waiting_llm_request` | session lock **之前** | 检测新消息到达；精确标记旧 LLM 请求 token 需丢弃；管理等待锁的消息队列 |
| `on_llm_request` | session lock **之后** | 记录请求 token；启用 `sentence_debounce_enabled` 时执行 BERT 完整性判断并管理缓冲区 |
| `on_llm_response` | LLM 响应返回后 | 按请求 token 精确检查是否需要丢弃响应 |

### Request Token 级丢弃

当前实现不再使用粗粒度的 `session_id` 级丢弃标记，而是先计算防抖 key，再为每一次真正放行给 LLM 的请求生成唯一 token。私聊的防抖 key 是原 `session_id`；群聊的防抖 key 是 `session_id + sender_id`，也就是群内按发送者独立防抖。

```
token = "{debounce_key}:{msg_id}:{seq}"
```

- `pending_llm_request_tokens`：记录每个防抖 key 当前正在等待响应的 token。
- `discard_llm_request_tokens`：记录需要丢弃响应的具体 token。

当 `cancel_on_new_message=true` 且同一防抖 key 已有 pending token 时，新消息会把**旧 token**加入 `discard_llm_request_tokens`，而不会标记"这个 session 的下一条回复"。旧响应返回时，只有 token 命中才清空；其他群友或后续请求的 token 不会误杀。

在群聊中，普通群友之间互不干扰：A 的回复还在生成时，A 继续补充会截断 A 自己的旧回复，并把 A 已缓存内容与新消息合并后重新交给模型；B 插话只进入 B 自己的防抖窗口，不会截断或合并 A 的内容。`qq_bypass_user_ids` 命中的白名单用户除外，白名单消息不会触发截断、缓存或合并。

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
  - 同一防抖 key 已有 pending LLM 请求时，将旧请求的 token 标记为 discard。
  - 群聊里普通群友按发送者独立防抖，跨用户插话不会截断旧回复，也不会合并上下文；白名单用户不会参与这套逻辑。
  - 对流式输出或模型错误响应，已发送出去的内容无法撤回；取消旧回复主要作用于最终 LLMResponse 的非流式发送阶段。
- **`false`**：
  - 不取消前一个正在等待 session lock 的消息。
  - 不因为 pending LLM 强制合并后续消息。
  - 后续消息按 AstrBot session lock 自然排队处理。
  - 同一用户连续发送的**未完整消息**仍会合并（依赖 `waiting_sessions`，与 cancel 开关无关）。

### 状态管理

| 状态集合 | 类型 | 作用 |
|----------|------|------|
| `buffers` | `Dict[debounce_key, MessageBuffer]` | 存储未完成的消息 |
| `waiting_sessions` | `Set[debounce_key]` | 标记正在等待更多消息的防抖 key |
| `pending_llm_sessions` | `Set[debounce_key]` | 记录正在处理 LLM 的防抖 key |
| `pending_llm_request_tokens` | `Dict[debounce_key, token]` | 记录当前正在等待响应的请求 token |
| `discard_llm_request_tokens` | `Set[token]` | 需要丢弃响应的具体 token |
| `monitor_tasks` | `Dict[debounce_key, Task]` | 超时监控任务 |
| `skip_debounce_msg_ids` | `Set[msg_id]` | 跳过防抖的伪造消息 ID |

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

## 🤝 贡献

欢迎提交 Issue 和 Pull Request！



## 📄 许可证

[Apache License 2.0](LICENSE)



**如果这个插件对你有帮助，欢迎给个 ⭐ Star！**

</div>




