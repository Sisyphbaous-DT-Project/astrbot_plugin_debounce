"""
AstrBot 消息防抖插件
使用 BERT 模型判断用户是否说完一句话，避免频繁调用 LLM
"""

import os
import time
import asyncio
from sys import maxsize
from typing import Dict, Optional, Set
from dataclasses import dataclass, field

import numpy as np
import onnxruntime as ort
from transformers import AutoTokenizer

from astrbot.api.event import filter, AstrMessageEvent
from astrbot.api.message_components import Plain
from astrbot.api.star import Context, Star, register
from astrbot.api.star import StarTools
from astrbot.api.provider import ProviderRequest, LLMResponse
from astrbot.api import logger, AstrBotConfig

try:
    from astrbot.core.utils.active_event_registry import active_event_registry
except ImportError:
    # AstrBot 旧版本没有该停止入口，后续逻辑会安全退回 token 丢弃。
    active_event_registry = None


@dataclass
class MessageBuffer:
    """消息缓冲区，用于存储用户未完成的消息"""
    messages: list = field(default_factory=list)
    last_update: float = field(default_factory=time.time)
    event: Optional[AstrMessageEvent] = None  # 保存最后一个event用于超时发送

    def add(self, message: str, event: AstrMessageEvent = None):
        self.messages.append(message)
        self.last_update = time.time()
        if event:
            self.event = event

    def get_full_text(self) -> str:
        return " ".join(self.messages)

    def clear(self):
        self.messages = []
        self.last_update = time.time()
        self.event = None

    def is_timeout(self, timeout_seconds: int) -> bool:
        if timeout_seconds <= 0:
            return False
        return time.time() - self.last_update > timeout_seconds


@dataclass
class PrivateRequestState:
    """私聊请求从生成到最终发送期间的精确状态。"""

    token: str
    debounce_key: str
    event: AstrMessageEvent
    request: ProviderRequest
    response: Optional[LLMResponse] = None
    phase: str = "running"
    superseded: bool = False
    history_suppressed: bool = False
    stop_attempted: bool = False
    stop_retry_needed: bool = False
    stop_retry_done: bool = False
    created_at: float = field(default_factory=time.time)


class PrivateMessageWakeFilter(filter.CustomFilter):
    """仅让本来会进入默认 Agent 的私聊参与抢占。"""

    def filter(self, event: AstrMessageEvent, cfg: AstrBotConfig) -> bool:
        return bool(getattr(event, "is_at_or_wake_command", False))


class SentenceClassifier:
    """句子完整性分类器"""

    def __init__(self, model_path: str, tokenizer_path: str):
        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)
        self.session = ort.InferenceSession(model_path)
        logger.debug(f"🚀 消息防抖模型已加载: {model_path}")

    def _predict_sync(self, text: str) -> tuple[float, float]:
        """
        同步预测（内部使用）
        """
        inputs = self.tokenizer(
            text,
            return_tensors="np",
            padding=True,
            truncation=True,
            max_length=64
        )

        outputs = self.session.run(
            output_names=["logits"],
            input_feed={
                "input_ids": inputs["input_ids"],
                "attention_mask": inputs["attention_mask"]
            }
        )

        logits = outputs[0]
        exp_logits = np.exp(logits - np.max(logits))  # 数值稳定的 softmax
        softmax_probs = exp_logits / np.sum(exp_logits, axis=-1, keepdims=True)

        score_send = float(softmax_probs[0][1])  # Label 1 = SEND
        return score_send, score_send

    async def predict(self, text: str) -> tuple[float, float]:
        """
        异步预测句子是否完整（使用线程池避免阻塞事件循环）
        返回: (完整概率, 完整概率)
        """
        return await asyncio.to_thread(self._predict_sync, text)



class DebouncePlugin(Star):
    # 消息/token 标记是跨 LLM 慢响应和 session lock 排队使用的凭据，不能按防抖超时时间短期清理。
    # 正常路径会在命中时删除；这里仅兜底清理异常丢失事件造成的长期残留。
    STALE_MARKER_TTL_SECONDS = 7 * 24 * 60 * 60

    def __init__(self, context: Context, config: AstrBotConfig):
        super().__init__(context)
        self.config = config
        logger.debug(f"插件配置: {dict(config)}")

        # 消息缓冲区 {debounce_key: MessageBuffer}
        self.buffers: Dict[str, MessageBuffer] = {}

        # 正在等待中的防抖 key 集合（等待更多消息）
        self.waiting_sessions: set = set()

        # 后台监控任务集合 {debounce_key: Task}
        self.monitor_tasks: Dict[str, asyncio.Task] = {}

        # 跳过防抖的消息ID集合（伪造的消息）
        self.skip_debounce_msg_ids: set = set()
        self.skip_debounce_msg_timestamps: Dict[str, float] = {}

        # 是否在新消息到达时取消旧 LLM 回复
        self.cancel_on_new_message: bool = self.config.get("cancel_on_new_message", True)

        # QQ 群聊白名单用户 ID 集合（统一转成字符串）
        self.qq_bypass_user_ids: Set[str] = set(
            str(uid) for uid in (self.config.get("qq_bypass_user_ids", []) or [])
        )

        # 正在处理 LLM 请求的防抖 key 集合
        self.pending_llm_sessions: set = set()

        # LLM 请求 token 序列号
        self._llm_request_seq: int = 0

        # 正在等待响应的 LLM 请求 token {debounce_key: request_token}
        self.pending_llm_request_tokens: Dict[str, str] = {}
        self.pending_llm_request_timestamps: Dict[str, float] = {}

        # 私聊请求会跨越 Agent 生成、结果装饰和最终发送；token 用于精确关联全过程。
        self.private_request_states: Dict[str, PrivateRequestState] = {}
        self._supports_agent_done_hook = hasattr(filter, "on_agent_done")

        # 需要丢弃响应的具体请求 token 集合
        self.discard_llm_request_tokens: set = set()
        self.discard_llm_request_token_timestamps: Dict[str, float] = {}

        # 正在等待 session lock 的消息ID {debounce_key: msg_id}
        self.waiting_msg_ids: Dict[str, str] = {}

        # 应该被取消的消息ID集合（在on_llm_request中直接取消）
        self.should_cancel_msg_ids: set = set()
        self.should_cancel_msg_timestamps: Dict[str, float] = {}

        # 分类器（延迟加载）
        self.classifier = None

        # 模型加载锁（防止并发加载）
        self._model_load_lock = asyncio.Lock()

        # 使用 StarTools 获取数据目录
        self.data_dir = StarTools.get_data_dir()

        # 超时检查任务
        self._timeout_task: Optional[asyncio.Task] = None

        # 插件卸载中标记，避免卸载期间重新创建监控任务
        self._terminating: bool = False

    @filter.on_astrbot_loaded()
    async def on_astrbot_loaded(self):
        """AstrBot 加载完成后的初始化"""
        # 启动后台清理任务
        self._timeout_task = asyncio.create_task(self._timeout_checker())
        logger.debug("消息防抖插件后台任务已启动")

        if not self.config.get("enabled", True):
            logger.debug("插件总开关未启用，跳过模型预加载")
            return

        if not self._is_sentence_debounce_enabled():
            logger.debug("句子完整性防抖未启用，跳过模型预加载")
            return

        # 异步预加载模型
        try:
            await self._load_classifier_async()
        except Exception as e:
            logger.warning(f"消息防抖插件模型预加载失败: {e}")
            logger.warning("插件将在首次使用时尝试加载模型")

    async def _load_classifier_async(self):
        """异步加载分类模型"""
        async with self._model_load_lock:
            if self.classifier is not None:
                return

            model_type = self.config.get("model_type", "small")
            model_dir = self.data_dir / "models" / model_type
            model_path = model_dir / "model.onnx"
            tokenizer_path = model_dir / "tokenizer"

            # 检查模型是否存在，不存在则自动下载
            if not model_path.exists():
                logger.debug(f"模型文件不存在，尝试从 ModelScope 下载: {model_type}")
                success = await asyncio.to_thread(
                    self._download_model_from_modelscope,
                    model_type,
                    str(model_dir)
                )
                if not success:
                    logger.error(f"❌ 模型下载失败: {model_type}")
                    raise FileNotFoundError(f"模型文件不存在且下载失败: {model_path}")

            if not tokenizer_path.exists():
                logger.error(f"❌ Tokenizer 不存在: {tokenizer_path}")
                raise FileNotFoundError(f"Tokenizer 不存在: {tokenizer_path}")

            # 在线程池中加载模型（避免阻塞）
            self.classifier = await asyncio.to_thread(
                SentenceClassifier,
                str(model_path),
                str(tokenizer_path)
            )
            logger.debug(f"✅ 消息防抖插件已加载模型: {model_type}")

    def _download_model_from_modelscope(self, model_type: str, target_dir: str) -> bool:
        """从 ModelScope 下载模型（同步方法，应在线程池中调用）"""
        try:
            from modelscope.hub.snapshot_download import snapshot_download

            # ModelScope 模型仓库映射
            model_repos = {
                "small": "advent259141/astrbot_debouncer_small",
                "normal": "advent259141/astrbot_debouncer_normal"
            }

            repo_id = model_repos.get(model_type)
            if not repo_id:
                logger.warning(f"模型类型 {model_type} 无需下载")
                return False

            logger.debug(f"🔄 正在从 ModelScope 下载模型: {repo_id}")

            # 下载到数据目录的 .cache
            cache_path = self.data_dir / ".cache"
            cache_dir = snapshot_download(
                repo_id,
                cache_dir=str(cache_path)
            )

            # 复制文件到目标目录
            import shutil
            os.makedirs(target_dir, exist_ok=True)

            # 复制模型文件
            src_model = os.path.join(cache_dir, "model", "model.onnx")
            if os.path.exists(src_model):
                shutil.copy2(src_model, os.path.join(target_dir, "model.onnx"))
                logger.debug("✅ 模型文件下载完成")

            # 复制 tokenizer 目录
            src_tokenizer = os.path.join(cache_dir, "tokenizer")
            dst_tokenizer = os.path.join(target_dir, "tokenizer")
            if os.path.exists(src_tokenizer):
                shutil.copytree(src_tokenizer, dst_tokenizer, dirs_exist_ok=True)
                logger.debug("✅ Tokenizer 文件下载完成")

            logger.debug(f"🎉 模型 {model_type} 下载成功")
            return True

        except ImportError:
            logger.error("❌ modelscope 库未安装，请运行: pip install modelscope")
            return False
        except Exception as e:
            logger.error(f"❌ 从 ModelScope 下载模型失败: {e}")
            import traceback
            logger.error(traceback.format_exc())
            return False

    def _get_debounce_key(self, event: AstrMessageEvent) -> str:
        """获取防抖窗口 key：群聊按发送者隔离，私聊沿用 session。"""
        session_id = event.message_obj.session_id
        if event.is_private_chat():
            # unified_msg_origin 包含平台实例、消息类型和 session，避免跨平台 session_id 撞车。
            return event.unified_msg_origin

        sender_id = event.get_sender_id()
        if not sender_id:
            logger.debug(f"[Debounce] 群聊消息缺少 sender_id，退回 session 级防抖: {session_id}")
            return session_id

        return f"{session_id}:{sender_id}"

    def _get_buffer(self, debounce_key: str) -> MessageBuffer:
        """获取或创建消息缓冲区"""
        if debounce_key not in self.buffers:
            self.buffers[debounce_key] = MessageBuffer()
        return self.buffers[debounce_key]

    @staticmethod
    def _has_automated_action(event: AstrMessageEvent) -> bool:
        """主动、定时和 Live 等非普通用户事件不参与私聊抢占。"""
        return bool(str(event.get_extra("action_type", "") or "").strip())

    @staticmethod
    def _is_slash_command(event: AstrMessageEvent) -> bool:
        """使用适配器原始文本判断斜杠命令，避免唤醒阶段移除前缀后误判。"""
        raw_text = getattr(event.message_obj, "message_str", "") or ""
        return str(raw_text).lstrip().startswith("/")

    def _is_private_hard_preempt_candidate(self, event: AstrMessageEvent) -> bool:
        """判断是否属于首版可安全抢占的普通纯文字私聊。"""
        if not event.is_private_chat() or self._has_automated_action(event):
            return False

        msg_id = event.message_obj.message_id
        if msg_id in self.skip_debounce_msg_ids:
            return False
        if self._is_slash_command(event):
            return False
        if not event.message_str or not event.message_str.strip():
            return False

        components = getattr(event.message_obj, "message", None)
        if components and not all(isinstance(component, Plain) for component in components):
            return False
        return True

    def _clear_private_command_buffer(self, debounce_key: str) -> None:
        """斜杠命令是聊天边界，不能把命令前的普通文本带入后续对话。"""
        task = self.monitor_tasks.pop(debounce_key, None)
        if task and not task.done():
            task.cancel()
        self.waiting_sessions.discard(debounce_key)
        self.waiting_msg_ids.pop(debounce_key, None)
        buffer = self.buffers.get(debounce_key)
        if buffer:
            buffer.clear()
        logger.debug(f"[Debounce] 斜杠命令清理私聊合并缓存: key={debounce_key}")

    @staticmethod
    def _has_sendable_event_result(event: AstrMessageEvent) -> bool:
        """判断装饰结束后的结果是否还会进入 AstrBot 的物理发送阶段。"""
        result = event.get_result()
        chain = getattr(result, "chain", None) if result is not None else None
        if not chain:
            return False

        # 复用核心的真实判空规则，避免本插件与 RespondStage 对媒体组件的理解分叉。
        try:
            from astrbot.core.pipeline.respond.stage import RespondStage

            validators = getattr(RespondStage, "_component_validators", {})
        except (ImportError, AttributeError):
            validators = {}

        has_valid_component = False
        normalized_chain = []
        for component in chain:
            if isinstance(component, Plain):
                if getattr(component, "text", "").strip():
                    normalized_chain.append(component)
                validator = validators.get(type(component))
                if callable(validator):
                    try:
                        has_valid_component = has_valid_component or bool(validator(component))
                    except Exception:
                        pass
                continue

            normalized_chain.append(component)
            validator = validators.get(type(component))
            if callable(validator):
                try:
                    has_valid_component = has_valid_component or bool(validator(component))
                except Exception:
                    pass

        # 旧版缺少验证表时，至少保持纯文本结果可正常进入发送阶段。
        if not validators:
            has_valid_component = any(
                isinstance(component, Plain) and getattr(component, "text", "").strip()
                for component in normalized_chain
            )

        if not has_valid_component or not normalized_chain:
            return False

        # RespondStage 会在后续跳过只有 Reply/At 的消息链，发送后钩子不会被调用。
        return not all(
            component.__class__.__name__ in {"At", "Reply"}
            for component in normalized_chain
        )

    @staticmethod
    def _get_already_delivered_result_reason(event: AstrMessageEvent) -> Optional[str]:
        """识别核心已经发送、因此不会再触发发送后钩子的结果。"""
        result = event.get_result()
        if result is None:
            return None

        result_content_type = getattr(result, "result_content_type", None)
        if (
            getattr(result_content_type, "name", "") == "STREAMING_FINISH"
            or event.get_extra("_streaming_finished", False)
        ):
            return "streaming_already_finished"

        sent_plain_texts = event.get_extra(
            "_send_message_to_user_current_session_plain_texts",
            [],
        )
        if not isinstance(sent_plain_texts, list):
            return None

        get_plain_text = getattr(result, "get_plain_text", None)
        try:
            if callable(get_plain_text):
                result_plain_text = str(get_plain_text() or "").strip()
            else:
                result_plain_text = "".join(
                    getattr(component, "text", "")
                    for component in (getattr(result, "chain", None) or [])
                    if isinstance(component, Plain)
                ).strip()
        except Exception:
            return None

        if not result_plain_text or result_plain_text not in sent_plain_texts:
            return None

        chain = getattr(result, "chain", None) or []
        if not chain:
            return None

        try:
            from astrbot.core.message.components import ComponentType

            plain_result_types = {
                ComponentType.Plain,
                ComponentType.Reply,
                ComponentType.At,
            }
            is_plain_result = all(
                getattr(component, "type", None) in plain_result_types
                for component in chain
            )
        except (ImportError, AttributeError):
            is_plain_result = all(
                component.__class__.__name__ in {"Plain", "Reply", "At"}
                for component in chain
            )

        if is_plain_result:
            return "direct_tool_result_already_sent"
        return None

    def _is_sentence_debounce_enabled(self) -> bool:
        """是否启用句子完整性防抖等待。"""
        return self.config.get("sentence_debounce_enabled", True)

    def _clear_sentence_debounce_state(self, reason: str) -> None:
        """清理句子完整性防抖产生的等待状态。"""
        debounce_keys = set(self.waiting_sessions) | set(self.monitor_tasks)
        monitor_tasks = list(self.monitor_tasks.values())
        for task in monitor_tasks:
            task.cancel()
        if self.buffers or self.waiting_sessions or self.monitor_tasks:
            logger.debug(f"[Debounce] 清理句子完整性防抖状态: {reason}")
        self.monitor_tasks.clear()
        self.waiting_sessions.clear()
        for debounce_key in debounce_keys:
            if debounce_key in self.pending_llm_request_tokens:
                continue
            if debounce_key in self.pending_llm_sessions:
                continue
            buffer = self.buffers.pop(debounce_key, None)
            if buffer:
                buffer.clear()

    def _ensure_monitor_task(self, debounce_key: str, timeout_seconds: int) -> None:
        """确保仍在等待的防抖 key 有超时监控任务。"""
        if self._terminating:
            return
        if timeout_seconds <= 0:
            return
        if debounce_key not in self.waiting_sessions:
            return
        buffer = self.buffers.get(debounce_key)
        if not buffer or not buffer.messages:
            return
        if debounce_key in self.monitor_tasks:
            return

        task = asyncio.create_task(self._monitor_debounce_key(debounce_key, timeout_seconds))
        self.monitor_tasks[debounce_key] = task
        logger.debug(f"[Debounce] 恢复监控任务: {debounce_key}")

    @staticmethod
    def _purge_stale_markers(marker_set: set, timestamps: Dict[str, float], ttl_seconds: int) -> None:
        """清理长期未命中的消息/请求标记。"""
        if ttl_seconds <= 0:
            return

        now = time.time()
        stale_keys = [
            key for key, created_at in timestamps.items()
            if now - created_at > ttl_seconds
        ]
        for key in stale_keys:
            marker_set.discard(key)
            timestamps.pop(key, None)

    def _is_qq_bypass(self, event: AstrMessageEvent) -> bool:
        """判断当前事件是否命中 QQ 群聊白名单"""
        if not self.qq_bypass_user_ids:
            return False

        group_id = event.get_group_id()
        sender_id = event.get_sender_id()
        if not group_id or not sender_id:
            return False
        if sender_id not in self.qq_bypass_user_ids:
            return False

        # 只在明确 QQ 平台生效
        qq_platforms = {"aiocqhttp", "qq_official", "qq_official_webhook", "onebot", "napcat", "qq"}

        platform_name = ""
        platform_id = ""
        try:
            platform_name = event.get_platform_name() or ""
        except Exception:
            pass
        try:
            platform_id = event.get_platform_id() or ""
        except Exception:
            pass
        if not platform_name and hasattr(event, "platform_meta") and event.platform_meta:
            platform_name = getattr(event.platform_meta, "name", "") or ""
            platform_id = getattr(event.platform_meta, "id", "") or ""

        name_hit = platform_name in qq_platforms
        id_hit = platform_id in qq_platforms
        if not name_hit and not id_hit:
            logger.debug(
                f"[Debounce] QQ白名单未命中（非QQ平台）: "
                f"group={group_id}, user={sender_id}, platform_name={platform_name}, platform_id={platform_id}"
            )
            return False

        return True

    def _generate_llm_request_token(self, debounce_key: str, msg_id: str) -> str:
        """生成唯一 LLM 请求 token"""
        self._llm_request_seq += 1
        return f"{debounce_key}:{msg_id}:{self._llm_request_seq}"

    def _record_llm_request_token(
        self,
        event: AstrMessageEvent,
        req: ProviderRequest,
        debounce_key: str,
        msg_id: str,
    ) -> str:
        """记录本次 LLM 请求 token 到 event extra 与 pending 映射"""
        token = self._generate_llm_request_token(debounce_key, msg_id)
        event.set_extra("_debounce_request_token", token)
        event.set_extra("_debounce_key", debounce_key)
        self.pending_llm_request_tokens[debounce_key] = token
        self.pending_llm_request_timestamps[debounce_key] = time.time()
        self.pending_llm_sessions.add(debounce_key)
        if event.is_private_chat():
            self.private_request_states[token] = PrivateRequestState(
                token=token,
                debounce_key=debounce_key,
                event=event,
                request=req,
            )
        return token

    def _get_private_request_state(self, token: Optional[str]) -> Optional[PrivateRequestState]:
        """获取 token 对应的私聊请求状态。"""
        if not token:
            return None
        return self.private_request_states.get(token)

    @staticmethod
    def _clear_event_result(event: AstrMessageEvent) -> None:
        """清空尚未发送的事件结果，但不停止当前事件传播。"""
        result = event.get_result()
        if result is None:
            return
        if getattr(result, "chain", None) is not None:
            result.chain = []
        if hasattr(result, "async_stream"):
            result.async_stream = None

    @staticmethod
    def _suppress_private_history(state: PrivateRequestState) -> None:
        """让 AstrBot 在 Agent 收尾时跳过被抢占回合的历史保存。"""
        if state.history_suppressed:
            return
        state.request.conversation = None
        state.history_suppressed = True

    def _mark_private_request_superseded(self, state: PrivateRequestState) -> None:
        """作废旧私聊请求；响应已生成时同时阻止其继续发送。"""
        if not state.superseded:
            state.superseded = True
            self.discard_llm_request_tokens.add(state.token)
            self.discard_llm_request_token_timestamps[state.token] = time.time()
            logger.debug(
                f"[Debounce] 私聊请求已作废: key={state.debounce_key}, token={state.token}"
            )

        if state.phase in {"response_ready", "decorating", "sent"}:
            if state.response is not None:
                self._discard_llm_response(state.event, state.response)
            self._clear_event_result(state.event)
            self._suppress_private_history(state)

    def _attempt_private_agent_stop(
        self,
        state: PrivateRequestState,
        new_event: AstrMessageEvent,
        retry: bool = False,
    ) -> None:
        """请求 AstrBot 停止旧 Agent；失败时保留 token 丢弃作为降级。"""
        if retry:
            if not state.stop_retry_needed or state.stop_retry_done:
                return
            state.stop_retry_done = True
        else:
            if state.stop_attempted:
                return
            state.stop_attempted = True

        registry_method = getattr(active_event_registry, "request_agent_stop_all", None)
        if not callable(registry_method):
            state.stop_retry_needed = False
            logger.debug(
                f"[Debounce] 当前 AstrBot 不支持 Agent stop，退回响应丢弃: token={state.token}"
            )
            return

        try:
            stopped_count = registry_method(
                new_event.unified_msg_origin,
                exclude=new_event,
            )
            state.stop_retry_needed = stopped_count == 0 and not state.stop_retry_done
            logger.debug(
                f"[Debounce] 请求停止旧私聊 Agent: key={state.debounce_key}, "
                f"token={state.token}, stopped={stopped_count}, retry={retry}"
            )
        except Exception as e:
            state.stop_retry_needed = not state.stop_retry_done
            logger.warning(
                f"[Debounce] 请求停止旧私聊 Agent 失败，退回响应丢弃: "
                f"token={state.token}, error={type(e).__name__}"
            )

    def _preempt_private_request(
        self,
        event: AstrMessageEvent,
        retry: bool = False,
    ) -> bool:
        """按私聊 key 精确作废旧请求，并请求其 Agent 停止。"""
        debounce_key = self._get_debounce_key(event)
        token = self.pending_llm_request_tokens.get(debounce_key)
        state = self._get_private_request_state(token)
        if state is None or state.event is event:
            return False

        self._mark_private_request_superseded(state)
        self._attempt_private_agent_stop(state, event, retry=retry)
        return True

    def _finalize_private_request(
        self,
        token: str,
        clear_buffer: bool,
        reason: str,
    ) -> None:
        """仅在 token 仍是该 key 当前请求时收尾私聊状态。"""
        state = self.private_request_states.pop(token, None)
        if state is None:
            return

        debounce_key = state.debounce_key
        is_current = self.pending_llm_request_tokens.get(debounce_key) == token
        if is_current:
            self.pending_llm_request_tokens.pop(debounce_key, None)
            self.pending_llm_request_timestamps.pop(debounce_key, None)
            self.pending_llm_sessions.discard(debounce_key)
            if clear_buffer and debounce_key in self.buffers and debounce_key not in self.waiting_sessions:
                self.buffers[debounce_key].clear()

        self.discard_llm_request_tokens.discard(token)
        self.discard_llm_request_token_timestamps.pop(token, None)
        logger.debug(
            f"[Debounce] 私聊请求收尾: key={debounce_key}, token={token}, "
            f"current={is_current}, clear_buffer={clear_buffer}, reason={reason}"
        )

    def _discard_llm_response(
        self,
        event: AstrMessageEvent,
        resp: LLMResponse,
    ) -> None:
        """丢弃 LLM 响应：清空所有可能产生用户可见输出的字段"""
        resp.completion_text = ""
        if resp.result_chain is not None:
            resp.result_chain.chain = []

        # 清理思考内容，避免 ResultDecorateStage 继续注入
        resp.reasoning_content = None
        resp.reasoning_signature = None
        if hasattr(event, "_extras"):
            event._extras.pop("_llm_reasoning_content", None)

        # 清理工具调用信息，避免后续插件继续触发工具流程
        # 使用 getattr 防御不同 AstrBot 版本或假响应对象
        if getattr(resp, "tools_call_name", None) is not None:
            resp.tools_call_name = []
        if getattr(resp, "tools_call_args", None) is not None:
            resp.tools_call_args = []
        if getattr(resp, "tools_call_ids", None) is not None:
            resp.tools_call_ids = []
        if getattr(resp, "tools_call_extra_content", None) is not None:
            resp.tools_call_extra_content = {}

    @filter.event_message_type(filter.EventMessageType.PRIVATE_MESSAGE, priority=maxsize - 2)
    @filter.custom_filter(PrivateMessageWakeFilter, priority=maxsize - 2)
    async def on_private_message_preempt(self, event: AstrMessageEvent) -> None:
        """在 Agent follow-up 捕获前，为普通纯文字私聊抢占旧请求。"""
        if self._terminating or not self.config.get("enabled", True):
            return
        if self.config.get("usage_scope", "both") == "group":
            return
        if self._has_automated_action(event):
            return

        debounce_key = self._get_debounce_key(event)
        if self._is_slash_command(event):
            self._clear_private_command_buffer(debounce_key)
            return
        if not self.cancel_on_new_message:
            return
        if not self._is_private_hard_preempt_candidate(event):
            return

        self._preempt_private_request(event)

    @filter.on_waiting_llm_request(priority=100)
    async def on_waiting_llm_request(self, event: AstrMessageEvent):
        """即将调用 LLM 时的通知（在 session lock 之前）- 用于检测新消息到达"""
        if self._terminating:
            return

        # 检查是否启用
        if not self.config.get("enabled", True):
            return

        if self._has_automated_action(event):
            return

        # 检查使用场景
        usage_scope = self.config.get("usage_scope", "both")
        is_private = event.is_private_chat()
        if usage_scope == "group" and is_private:
            return
        if usage_scope == "private" and not is_private:
            return

        session_id = event.message_obj.session_id
        debounce_key = self._get_debounce_key(event)
        msg_id = event.message_obj.message_id

        if is_private and self._is_slash_command(event):
            self._clear_private_command_buffer(debounce_key)
            return

        # QQ 群聊白名单直接跳过
        if self._is_qq_bypass(event):
            logger.debug(
                f"[Debounce] QQ白名单命中，跳过防抖: "
                f"group={event.get_group_id()}, user={event.get_sender_id()}, msg_id={msg_id}"
            )
            return

        # 跳过伪造消息
        if msg_id in self.skip_debounce_msg_ids:
            # 不在这里移除，留到 on_llm_request 移除
            logger.debug(f"[Debounce] 检测到伪造消息（跳过状态检查）: {debounce_key}")
            return

        if not self._is_sentence_debounce_enabled():
            self._clear_sentence_debounce_state("on_waiting_llm_request")

        # 记录当前消息正在等待锁
        # cancel_on_new_message=true 时：新消息到达会取消前一个正在等待锁的消息，并取而代之
        # cancel_on_new_message=false 时：不主动干预因 session lock 排队的消息，避免覆盖旧消息的 waiting 记录
        if self.cancel_on_new_message:
            if debounce_key in self.waiting_msg_ids:
                old_msg_id = self.waiting_msg_ids[debounce_key]
                self.should_cancel_msg_ids.add(old_msg_id)
                self.should_cancel_msg_timestamps[old_msg_id] = time.time()
                logger.debug(
                    f"[Debounce] 标记前一个等待中的消息应被取消: "
                    f"session={session_id}, key={debounce_key}, msg_id={old_msg_id}"
                )
            self.waiting_msg_ids[debounce_key] = msg_id
        else:
            if debounce_key not in self.waiting_msg_ids:
                self.waiting_msg_ids[debounce_key] = msg_id
            else:
                logger.debug(
                    f"[Debounce] cancel_on_new_message 已关闭，保留前一个等待中的消息记录: "
                    f"session={session_id}, key={debounce_key}, "
                    f"existing_msg_id={self.waiting_msg_ids[debounce_key]}, new_msg_id={msg_id}"
                )

        # 取消之前的监控任务（同一用户连续未完整消息的合并逻辑需要重启监控）
        if debounce_key in self.monitor_tasks:
            self.monitor_tasks[debounce_key].cancel()
            del self.monitor_tasks[debounce_key]
            logger.debug(f"[Debounce] 新消息到达，取消监控任务: {debounce_key}")

        # 普通群聊消息按发送者独立防抖：同一群友的新消息会截断自己的旧回复，
        # 但丢弃响应必须精确到旧请求 token，避免误杀后续请求。
        if debounce_key in self.pending_llm_request_tokens:
            old_token = self.pending_llm_request_tokens[debounce_key]
            if self.cancel_on_new_message:
                if is_private and self._is_private_hard_preempt_candidate(event):
                    # 早期消息处理器已做过首次尝试；此处仅在需要时补一次 stop。
                    state = self._get_private_request_state(old_token)
                    retry = bool(state and state.superseded)
                    if not self._preempt_private_request(event, retry=retry):
                        self.discard_llm_request_tokens.add(old_token)
                        self.discard_llm_request_token_timestamps[old_token] = time.time()
                else:
                    self.discard_llm_request_tokens.add(old_token)
                    self.discard_llm_request_token_timestamps[old_token] = time.time()
                    logger.debug(
                        f"[Debounce] 新消息到达，标记旧LLM请求需要丢弃: "
                        f"session={session_id}, key={debounce_key}, old_token={old_token}, "
                        f"new_msg_id={msg_id}, new_sender_id={event.get_sender_id()}"
                    )
            else:
                logger.debug(
                    f"[Debounce] cancel_on_new_message 已关闭，不丢弃旧LLM请求: "
                    f"session={session_id}, key={debounce_key}, old_token={old_token}, new_msg_id={msg_id}"
                )

    @filter.on_llm_request(priority=100)
    async def on_llm_request(self, event: AstrMessageEvent, req: ProviderRequest):
        """核心防抖逻辑"""
        if self._terminating:
            return

        # 检查是否启用
        if not self.config.get("enabled", True):
            return

        if self._has_automated_action(event):
            return

        # 检查使用场景
        usage_scope = self.config.get("usage_scope", "both")
        is_private = event.is_private_chat()
        if usage_scope == "group" and is_private:
            return
        if usage_scope == "private" and not is_private:
            return

        session_id = event.message_obj.session_id
        debounce_key = self._get_debounce_key(event)
        message_text = event.message_str.strip()
        msg_id = event.message_obj.message_id

        if is_private and self._is_slash_command(event):
            self._clear_private_command_buffer(debounce_key)
            return

        # QQ 群聊白名单直接跳过
        if self._is_qq_bypass(event):
            logger.debug(
                f"[Debounce] QQ白名单命中，跳过防抖: "
                f"group={event.get_group_id()}, user={event.get_sender_id()}, msg_id={msg_id}"
            )
            # 白名单消息不占用 waiting_msg_ids，避免影响普通用户的防抖状态
            if self.waiting_msg_ids.get(debounce_key) == msg_id:
                del self.waiting_msg_ids[debounce_key]
            return

        # 清除等待记录（当前消息获得了锁）
        if self.waiting_msg_ids.get(debounce_key) == msg_id:
            del self.waiting_msg_ids[debounce_key]

        # 优先检查：如果这条消息被标记为应该取消，加入buffer后取消
        if msg_id in self.should_cancel_msg_ids:
            self.should_cancel_msg_ids.remove(msg_id)
            self.should_cancel_msg_timestamps.pop(msg_id, None)
            if not self._is_sentence_debounce_enabled():
                logger.debug(
                    f"[Debounce] 句子完整性防抖已关闭，旧排队消息加入合并缓存并取消: "
                    f"session={session_id}, key={debounce_key}, msg_id={msg_id}"
                )
                if message_text:
                    buffer = self._get_buffer(debounce_key)
                    buffer.add(message_text, event)
                event.stop_event()
                return

            timeout_seconds = self.config.get("timeout_seconds", 30)
            if not message_text:
                self._ensure_monitor_task(debounce_key, timeout_seconds)
                event.stop_event()
                return
            # 将消息加入buffer，确保它能与后续消息合并
            buffer = self._get_buffer(debounce_key)
            buffer.add(message_text, event)
            # 标记为等待状态，以便后续消息能合并
            self.waiting_sessions.add(debounce_key)
            logger.debug(
                f"[Debounce] 消息已加入buffer但被取消（等待合并）: "
                f"session={session_id}, key={debounce_key}, msg_id={msg_id}"
            )
            self._ensure_monitor_task(debounce_key, timeout_seconds)
            event.stop_event()
            return

        if not self._is_sentence_debounce_enabled():
            self._clear_sentence_debounce_state("on_llm_request")
            if msg_id in self.skip_debounce_msg_ids:
                self.skip_debounce_msg_ids.remove(msg_id)
                self.skip_debounce_msg_timestamps.pop(msg_id, None)
                self._record_llm_request_token(event, req, debounce_key, msg_id)
                logger.debug(
                    f"[Debounce] 句子完整性防抖已关闭，伪造消息直接通过: "
                    f"session={session_id}, key={debounce_key}, "
                    f"token={event.get_extra('_debounce_request_token')}"
                )
                return
            buffer = self._get_buffer(debounce_key)
            should_merge = self.cancel_on_new_message and bool(buffer.messages)
            if buffer.messages and not should_merge:
                logger.debug(
                    f"[Debounce] 句子完整性防抖已关闭，当前消息独立处理，重置旧buffer: "
                    f"session={session_id}, key={debounce_key}, old_buffer消息数: {len(buffer.messages)}"
                )
                buffer.clear()
            if message_text:
                buffer.add(message_text, event)
            if should_merge and len(buffer.messages) > 1:
                req.prompt = buffer.get_full_text()
                logger.debug(f"[Debounce] 句子完整性防抖已关闭，合并消息直接发送: {req.prompt}")
            self._record_llm_request_token(event, req, debounce_key, msg_id)
            logger.debug(
                f"[Debounce] 句子完整性防抖已关闭，当前消息直接进入 LLM: "
                f"session={session_id}, key={debounce_key}, "
                f"token={event.get_extra('_debounce_request_token')}"
            )
            return

        # 检查模型是否加载成功，如果未加载则尝试加载
        if self.classifier is None:
            try:
                await self._load_classifier_async()
            except Exception as e:
                logger.warning(f"模型加载失败，跳过防抖: {e}")
                self._ensure_monitor_task(debounce_key, self.config.get("timeout_seconds", 30))
                return

        if self.classifier is None:
            self._ensure_monitor_task(debounce_key, self.config.get("timeout_seconds", 30))
            return

        if not message_text:
            self._ensure_monitor_task(debounce_key, self.config.get("timeout_seconds", 30))
            return

        # 跳过伪造消息（已经是超时后主动发送的，直接通过）
        if msg_id in self.skip_debounce_msg_ids:
            self.skip_debounce_msg_ids.remove(msg_id)
            self.skip_debounce_msg_timestamps.pop(msg_id, None)
            # 记录本次 LLM 请求 token
            self._record_llm_request_token(event, req, debounce_key, msg_id)
            logger.debug(
                f"[Debounce] 伪造消息直接通过: "
                f"session={session_id}, key={debounce_key}, token={event.get_extra('_debounce_request_token')}"
            )
            return

        buffer = self._get_buffer(debounce_key)
        threshold = self.config.get("send_threshold", 0.5)
        timeout_seconds = self.config.get("timeout_seconds", 30)

        # 如果旧回复已被截断，它的文本会保留在 buffer 中，等待下一条普通消息合并后重新请求。
        # 因此即使 pending token 已随旧响应清理，也要把已有 buffer 作为合并条件。
        should_merge = (debounce_key in self.waiting_sessions) or (
            self.cancel_on_new_message and debounce_key in self.pending_llm_sessions
        ) or (
            self.cancel_on_new_message and bool(buffer.messages)
        )

        if should_merge:
            buffer.add(message_text, event)
            logger.debug(
                f"消息已添加到缓冲区: session={session_id}, "
                f"key={debounce_key}, buffer消息数: {len(buffer.messages)}"
            )

            # 优化：如果buffer中有多条消息（说明有被取消的消息），直接发送
            if len(buffer.messages) > 1:
                # 取消监控任务
                if debounce_key in self.monitor_tasks:
                    self.monitor_tasks[debounce_key].cancel()
                    del self.monitor_tasks[debounce_key]

                # 清除等待标记
                self.waiting_sessions.discard(debounce_key)

                # 直接发送合并消息
                full_text = buffer.get_full_text()
                req.prompt = full_text
                logger.debug(f"[Debounce] 多条消息合并直接发送（跳过判断）: {full_text}")

                # 注意：不清空buffer！等LLM成功响应后再清空
                # 因为在响应前可能还有新消息到达,需要全部合并

                # 旧 LLM 响应到达时会通过具体 token 判断是否丢弃

                # 标记该防抖 key 正在处理新的 LLM 请求
                self._record_llm_request_token(event, req, debounce_key, msg_id)
                return

            # 只有一条消息，需要判断完整性
            full_text = buffer.get_full_text()
            score_send, _ = await self.classifier.predict(full_text)
            is_complete = score_send >= threshold
            logger.debug(f"完整概率: {score_send:.2f} | 判定: {'发送' if is_complete else '继续等待'}")

            if is_complete:
                # 现在完整了，取消监控任务
                if debounce_key in self.monitor_tasks:
                    self.monitor_tasks[debounce_key].cancel()
                    del self.monitor_tasks[debounce_key]

                # 清除等待标记
                self.waiting_sessions.discard(debounce_key)

                # 修改 ProviderRequest 的 prompt 为合并后的完整文本
                req.prompt = full_text
                logger.debug(f"[Debounce] 合并消息发送: {full_text}")

                # 注意：不清空buffer！等LLM成功响应后再清空

                # 标记该防抖 key 正在处理新的 LLM 请求
                self._record_llm_request_token(event, req, debounce_key, msg_id)
                return  # 让这条消息正常发送
            else:
                # 还是不完整，阻止当前消息
                event.stop_event()

                # 重新启动监控任务（因为之前的任务在 on_waiting_llm_request 中被取消了）
                self._ensure_monitor_task(debounce_key, timeout_seconds)
                return

        # 当前消息不需要合并时，丢弃同 key 上一轮遗留的 buffer。
        # 典型场景：cancel_on_new_message=false 且上一条完整消息仍在等待 LLM 响应。
        if buffer.messages:
            logger.debug(
                f"[Debounce] 当前消息独立处理，重置旧buffer: "
                f"session={session_id}, key={debounce_key}, old_buffer消息数: {len(buffer.messages)}"
            )
            buffer.clear()

        # 首次收到消息，添加到buffer
        buffer.add(message_text, event)
        full_text = buffer.get_full_text()

        # 判断完整性（异步调用）
        score_send, _ = await self.classifier.predict(full_text)
        is_complete = score_send >= threshold
        logger.debug(f"完整概率: {score_send:.2f} | 判定: {'发送' if is_complete else '等待'}")

        if is_complete:
            # 完整，让消息通过（不清空buffer,等LLM响应后清空）
            # 标记该防抖 key 正在处理 LLM 请求
            self._record_llm_request_token(event, req, debounce_key, msg_id)
            return
        else:
            # 不完整，阻止发送，启动监控任务
            event.stop_event()
            self.waiting_sessions.add(debounce_key)

            # 启动后台监控任务（如果还没有）
            self._ensure_monitor_task(debounce_key, timeout_seconds)
            return

    @filter.on_llm_response(priority=maxsize - 2)
    async def on_llm_response(self, event: AstrMessageEvent, resp: LLMResponse):
        """高优先级处理响应，先让其他插件看不到已经作废的旧回复。"""
        if self._terminating:
            return

        if not self.config.get("enabled", True):
            return

        if self._has_automated_action(event):
            return

        # 检查使用场景
        usage_scope = self.config.get("usage_scope", "both")
        is_private = event.is_private_chat()
        if usage_scope == "group" and is_private:
            return
        if usage_scope == "private" and not is_private:
            return

        # QQ 群聊白名单直接跳过
        if self._is_qq_bypass(event):
            logger.debug(
                f"[Debounce] QQ白名单命中，跳过防抖: "
                f"group={event.get_group_id()}, user={event.get_sender_id()}, "
                f"msg_id={event.message_obj.message_id}"
            )
            return

        session_id = event.message_obj.session_id
        debounce_key = event.get_extra("_debounce_key") or self._get_debounce_key(event)
        token = event.get_extra("_debounce_request_token")

        current_pending_token = self.pending_llm_request_tokens.get(debounce_key)
        response_is_current = token is not None and current_pending_token == token

        # 私聊请求必须保留到最终发送后，才能覆盖结果装饰和发送前的竞态窗口。
        if is_private:
            state = self._get_private_request_state(token)
            if state is not None:
                state.response = resp
                state.phase = "response_ready"
                if state.superseded:
                    logger.debug(
                        f"[Debounce] 已丢弃被新私聊抢占的 LLM 回复: "
                        f"key={debounce_key}, token={token}"
                    )
                    self._discard_llm_response(event, resp)
                return

        # 检查是否需要丢弃这个回复（精确匹配请求 token）
        if token and token in self.discard_llm_request_tokens:
            logger.debug(
                f"[Debounce] 已丢弃过时的 LLM 回复: "
                f"session={session_id}, key={debounce_key}, token={token}"
            )
            self._discard_llm_response(event, resp)
            self.discard_llm_request_tokens.discard(token)
            self.discard_llm_request_token_timestamps.pop(token, None)
        elif token:
            # token 存在但未命中 discard，说明是正常响应
            logger.debug(
                f"[Debounce] LLM 响应 token 未命中丢弃: "
                f"session={session_id}, key={debounce_key}, token={token}"
            )
            # 只有当前最新请求成功响应时才清空 buffer，避免旧响应误清同 key 的新消息。
            if (
                response_is_current
                and debounce_key in self.buffers
                and debounce_key not in self.waiting_sessions
            ):
                self.buffers[debounce_key].clear()
                logger.debug(f"[Debounce] LLM响应成功,清空buffer: {debounce_key}")
            elif not response_is_current:
                logger.debug(
                    f"[Debounce] 响应不是当前最新请求，保留buffer: "
                    f"session={session_id}, key={debounce_key}, current={token}, pending={current_pending_token}"
                )
        else:
            # 没有 token 的响应只在没有其它 pending 请求时清理，避免跨请求误清 buffer。
            if (
                debounce_key not in self.pending_llm_request_tokens
                and debounce_key in self.buffers
                and debounce_key not in self.waiting_sessions
            ):
                self.buffers[debounce_key].clear()
                logger.debug(f"[Debounce] LLM响应成功,清空buffer: {debounce_key}")

        # 清除待处理标记(无论是否丢弃,这个LLM会话都已结束)
        # 仅当 pending token 与当前 token 一致时才删除，避免旧响应误删新请求的 token
        if debounce_key in self.pending_llm_request_tokens:
            if self.pending_llm_request_tokens[debounce_key] == token:
                del self.pending_llm_request_tokens[debounce_key]
                self.pending_llm_request_timestamps.pop(debounce_key, None)
                self.pending_llm_sessions.discard(debounce_key)
            else:
                logger.debug(
                    f"[Debounce] pending token 与当前响应不一致，保留新请求: "
                    f"session={session_id}, key={debounce_key}, "
                    f"current={token}, pending={self.pending_llm_request_tokens[debounce_key]}"
                )
        else:
            self.pending_llm_sessions.discard(debounce_key)
            self.pending_llm_request_timestamps.pop(debounce_key, None)

    @filter.on_llm_response(priority=-maxsize)
    async def on_llm_response_history_fallback(
        self,
        event: AstrMessageEvent,
        resp: LLMResponse,
    ) -> None:
        """旧 AstrBot 没有 on_agent_done 时，在响应末尾阻止抢占回合写历史。"""
        if self._terminating or self._supports_agent_done_hook:
            return
        if not self.config.get("enabled", True) or self._has_automated_action(event):
            return

        token = event.get_extra("_debounce_request_token")
        state = self._get_private_request_state(token)
        if state and state.superseded:
            self._discard_llm_response(event, resp)
            self._suppress_private_history(state)
            self._finalize_private_request(token, clear_buffer=False, reason="legacy_response")

    if hasattr(filter, "on_agent_done"):

        @filter.on_agent_done(priority=-maxsize)
        async def on_agent_done_history(
            self,
            event: AstrMessageEvent,
            run_context,
            resp: LLMResponse,
        ) -> None:
            """Agent 已经结束后再切断 conversation，避免影响运行中的上下文插件。"""
            if self._terminating or not self.config.get("enabled", True):
                return
            if self._has_automated_action(event):
                return

            token = event.get_extra("_debounce_request_token")
            state = self._get_private_request_state(token)
            if state and state.superseded:
                self._discard_llm_response(event, resp)
                self._suppress_private_history(state)
                self._finalize_private_request(token, clear_buffer=False, reason="agent_done")

    @filter.on_decorating_result(priority=-maxsize)
    async def on_decorating_result(self, event: AstrMessageEvent) -> None:
        """在其他输出插件完成后，最后一次拦截已作废的私聊结果。"""
        if self._terminating or not self.config.get("enabled", True):
            return
        if self._has_automated_action(event):
            return

        token = event.get_extra("_debounce_request_token")
        state = self._get_private_request_state(token)
        if state is None:
            return

        state.phase = "decorating"
        if state.superseded:
            self._clear_event_result(event)
            self._suppress_private_history(state)
            logger.debug(
                f"[Debounce] 发送前拦截已作废私聊结果: "
                f"key={state.debounce_key}, token={token}"
            )
            # 结果已清空，AstrBot 会提前结束响应阶段，不会再触发 after_message_sent。
            self._finalize_private_request(
                token,
                clear_buffer=False,
                reason="discarded_before_send",
            )
        elif delivered_reason := self._get_already_delivered_result_reason(event):
            # 流式完成或 send_message_to_user 已经物理发送了同一最终文本；
            # 核心会跳过重复发送，也不会触发 after_message_sent。
            self._finalize_private_request(
                token,
                clear_buffer=True,
                reason=delivered_reason,
            )
        elif not self._has_sendable_event_result(event):
            # 其他输出插件可能主动清空结果；未物理发送的请求不能清 buffer，
            # 但必须释放 token，避免后续普通消息误以为旧 Agent 仍在运行。
            self._finalize_private_request(
                token,
                clear_buffer=False,
                reason="empty_decorated_result",
            )

    @filter.after_message_sent(priority=-maxsize)
    async def on_after_message_sent(self, event: AstrMessageEvent) -> None:
        """只有最终发送阶段结束后才释放正常私聊的 buffer 与 pending 状态。"""
        if self._terminating or self._has_automated_action(event):
            return

        token = event.get_extra("_debounce_request_token")
        state = self._get_private_request_state(token)
        if state is None:
            return

        state.phase = "sent"
        self._finalize_private_request(
            token,
            clear_buffer=not state.superseded,
            reason="after_message_sent",
        )

    async def _timeout_checker(self):
        """后台任务：定期清理过期的缓冲区"""
        while True:
            await asyncio.sleep(60)  # 每分钟检查一次

            timeout_seconds = self.config.get("timeout_seconds", 30)

            # 清理过期的缓冲区（超过3倍超时时间）
            if timeout_seconds > 0:
                expired_keys = []
                for debounce_key, buffer in self.buffers.items():
                    if debounce_key in self.pending_llm_request_tokens:
                        continue
                    if buffer.messages and buffer.is_timeout(timeout_seconds * 3):
                        expired_keys.append(debounce_key)

                for debounce_key in expired_keys:
                    self.waiting_sessions.discard(debounce_key)
                    task = self.monitor_tasks.pop(debounce_key, None)
                    if task and not task.done():
                        task.cancel()
                    del self.buffers[debounce_key]
                    logger.debug(f"[防抖] 清理过期缓冲区: {debounce_key}")

            now = time.time()
            stale_pending_keys = [
                debounce_key
                for debounce_key, created_at in self.pending_llm_request_timestamps.items()
                if now - created_at > self.STALE_MARKER_TTL_SECONDS
            ]
            for debounce_key in stale_pending_keys:
                token = self.pending_llm_request_tokens.get(debounce_key)
                if token and token in self.private_request_states:
                    self._finalize_private_request(
                        token,
                        clear_buffer=False,
                        reason="stale_pending",
                    )
                else:
                    self.pending_llm_request_tokens.pop(debounce_key, None)
                    self.pending_llm_request_timestamps.pop(debounce_key, None)
                    self.pending_llm_sessions.discard(debounce_key)
                logger.debug(f"[防抖] 清理长期未响应的 pending LLM 状态: {debounce_key}")

            stale_private_tokens = [
                token
                for token, state in self.private_request_states.items()
                if now - state.created_at > self.STALE_MARKER_TTL_SECONDS
            ]
            for token in stale_private_tokens:
                self._finalize_private_request(
                    token,
                    clear_buffer=False,
                    reason="stale_private_state",
                )

            self._purge_stale_markers(
                self.discard_llm_request_tokens,
                self.discard_llm_request_token_timestamps,
                self.STALE_MARKER_TTL_SECONDS,
            )
            self._purge_stale_markers(
                self.skip_debounce_msg_ids,
                self.skip_debounce_msg_timestamps,
                self.STALE_MARKER_TTL_SECONDS,
            )
            self._purge_stale_markers(
                self.should_cancel_msg_ids,
                self.should_cancel_msg_timestamps,
                self.STALE_MARKER_TTL_SECONDS,
            )

    async def terminate(self):
        """插件卸载时的清理"""
        self._terminating = True

        # 卸载可能早于旧 Agent 的 on_agent_done；先阻止已作废请求反写历史。
        for state in self.private_request_states.values():
            if state.superseded:
                self._suppress_private_history(state)

        if self._timeout_task:
            self._timeout_task.cancel()
            try:
                await self._timeout_task
            except asyncio.CancelledError:
                pass

        monitor_tasks = list(self.monitor_tasks.values())
        for task in monitor_tasks:
            task.cancel()
        if monitor_tasks:
            await asyncio.gather(*monitor_tasks, return_exceptions=True)

        self.buffers.clear()
        self.pending_llm_sessions.clear()
        self.pending_llm_request_tokens.clear()
        self.pending_llm_request_timestamps.clear()
        self.private_request_states.clear()
        self.discard_llm_request_tokens.clear()
        self.discard_llm_request_token_timestamps.clear()
        self.skip_debounce_msg_ids.clear()
        self.skip_debounce_msg_timestamps.clear()
        self.waiting_sessions.clear()
        self.monitor_tasks.clear()
        self.waiting_msg_ids.clear()
        self.should_cancel_msg_ids.clear()
        self.should_cancel_msg_timestamps.clear()
        self.classifier = None
        logger.debug("🛑 消息防抖插件已卸载")

    async def _monitor_debounce_key(self, debounce_key: str, timeout_seconds: int):
        """监控防抖 key 超时，超时后伪造事件发送"""
        try:
            # 等待超时时间
            await asyncio.sleep(timeout_seconds)

            if not self.config.get("enabled", True) or not self._is_sentence_debounce_enabled():
                self.waiting_sessions.discard(debounce_key)
                buffer = self.buffers.pop(debounce_key, None)
                if buffer:
                    buffer.clear()
                logger.debug(f"[Debounce] 防抖等待已关闭，取消超时伪造事件: {debounce_key}")
                return

            # 检查buffer是否还在等待（可能已被新消息触发发送）
            if debounce_key not in self.waiting_sessions:
                return

            buffer = self.buffers.get(debounce_key)
            if not buffer:
                return

            # 超时了，获取缓存的消息和event
            full_text = buffer.get_full_text()
            saved_event = buffer.event

            if not full_text or not saved_event:
                return

            logger.debug(f"[Debounce] 等待超时，伪造事件发送: {debounce_key}")

            # 清除等待状态
            self.waiting_sessions.discard(debounce_key)
            buffer.clear()

            # 伪造一个新消息事件
            await self._send_fake_event(saved_event, full_text)

        except asyncio.CancelledError:
            # 任务被取消（有新消息到达）
            logger.debug(f"[Debounce] 监控任务被取消: {debounce_key}")
        except Exception as e:
            logger.error(f"[Debounce] 超时发送失败: {e}")
            import traceback
            logger.error(traceback.format_exc())
        finally:
            # 只清理当前任务自己的记录，避免旧任务误删同 key 的新监控任务。
            if self.monitor_tasks.get(debounce_key) is asyncio.current_task():
                self.monitor_tasks.pop(debounce_key, None)

    async def _send_fake_event(self, original_event: AstrMessageEvent, message_text: str):
        """伪造一个消息事件并发送到EventBus"""
        try:
            from astrbot.core.star.star_tools import StarTools
            from astrbot.core.message.components import Plain

            # 保留原始消息的富文本组件(图片、表情等)
            # 只替换文本部分,保留其他富文本元素
            original_message = original_event.message_obj.message
            new_message_components = []

            # 遍历原始消息组件,保留非Plain类型的组件(如图片、表情等)
            for component in original_message:
                if not isinstance(component, Plain):
                    new_message_components.append(component)

            # 在开头添加合并后的文本
            new_message_components.insert(0, Plain(message_text))

            # 创建新消息对象
            new_message = await StarTools.create_message(
                type=str(original_event.message_obj.type.value),
                self_id=original_event.get_self_id(),
                session_id=original_event.session_id,
                sender=original_event.message_obj.sender,
                message=new_message_components,
                message_str=message_text,
                group_id=original_event.get_group_id() or ""
            )

            # 标记这个消息需要跳过防抖
            self.skip_debounce_msg_ids.add(new_message.message_id)
            self.skip_debounce_msg_timestamps[new_message.message_id] = time.time()

            platform = ""
            try:
                platform = original_event.get_platform_id() or ""
            except Exception:
                pass
            if not platform:
                platform = original_event.get_platform_name()

            # 伪造事件并提交
            await StarTools.create_event(
                abm=new_message,
                platform=platform,
                is_wake=True
            )

            logger.debug(f"[Debounce] 已伪造事件发送: {message_text[:50]}")

        except Exception as e:
            logger.error(f"[Debounce] 伪造事件失败: {e}")
            import traceback
            logger.error(traceback.format_exc())
