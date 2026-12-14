from __future__ import annotations

import asyncio
import re
import sys
from types import SimpleNamespace
from types import ModuleType

import pytest

if "onnxruntime" not in sys.modules:
    onnxruntime = ModuleType("onnxruntime")
    onnxruntime.InferenceSession = object
    sys.modules["onnxruntime"] = onnxruntime
if "transformers" not in sys.modules:
    transformers = ModuleType("transformers")
    transformers.AutoTokenizer = object
    sys.modules["transformers"] = transformers

from astrbot.core.agent.hooks import BaseAgentRunHooks
from astrbot.core.agent.message import Message
from astrbot.core.agent.run_context import ContextWrapper
from astrbot.core.agent.runners.tool_loop_agent_runner import ToolLoopAgentRunner
from astrbot.core.agent.tool import FunctionTool, ToolSet
history = pytest.importorskip(
    "astrbot.core.astr_agent_runtime.history",
    reason="旧宿主没有事件历史入口，保留原有 Debounce 兼容路径",
)
from astrbot.core.db.po import Conversation
from astrbot.core.db.sqlite import SQLiteDatabase
from astrbot.core.provider.entities import LLMResponse, ProviderRequest
from astrbot.core.provider.provider import Provider
from mcp.types import CallToolResult, TextContent

import main as debounce_main


class Event:
    def __init__(self, text, message_id="old"):
        self.message_str = text
        self.unified_msg_origin = "test:GroupMessage:room"
        self._extras = {}
        self.message_obj = SimpleNamespace(
            session_id="room", message_id=message_id, message_str=text,
            message=[], sender=SimpleNamespace(user_id="alice"),
        )

    def is_private_chat(self):
        return False

    def get_sender_id(self):
        return "alice"

    def get_group_id(self):
        return "room"

    def get_platform_name(self):
        return "test"

    def get_platform_id(self):
        return "test"

    def set_extra(self, key, value):
        self._extras[key] = value

    def get_extra(self, key=None, default=None):
        return self._extras if key is None else self._extras.get(key, default)


class OfflineProvider(Provider):
    def __init__(self):
        super().__init__({"id": "offline", "modalities": ["text", "tool_use"]}, {})
        self.set_model("offline")
        self.calls = 0
        self.final_response = None

    def get_current_key(self):
        return ""

    def set_key(self, key):
        raise AssertionError("合成 Provider 不接受密钥")

    async def get_models(self):
        return [self.get_model()]

    async def text_chat(self, **kwargs):
        self.calls += 1
        if self.calls == 1:
            return LLMResponse(
                role="assistant", completion_text="",
                tools_call_name=["probe"], tools_call_args=[{}], tools_call_ids=["call-1"],
            )
        self.final_response = LLMResponse(role="assistant", completion_text="HIDDEN_REPLY")
        return self.final_response


class ToolExecutor:
    def execute(self, *args, **kwargs):
        async def result():
            yield CallToolResult(content=[TextContent(type="text", text="TOOL_RESULT")])
        return result()


def make_plugin():
    plugin = debounce_main.DebouncePlugin.__new__(debounce_main.DebouncePlugin)
    plugin.config = {
        "enabled": True, "usage_scope": "both", "sentence_debounce_enabled": False,
        "cancel_on_new_message": True, "timeout_seconds": 30,
    }
    for key in (
        "buffers", "monitor_tasks", "skip_debounce_msg_timestamps",
        "pending_llm_request_tokens", "pending_llm_request_timestamps",
        "private_request_states", "discard_llm_request_token_timestamps",
        "waiting_msg_ids", "should_cancel_msg_timestamps",
    ):
        setattr(plugin, key, {})
    for key in (
        "waiting_sessions", "skip_debounce_msg_ids", "qq_bypass_user_ids",
        "pending_llm_sessions", "discard_llm_request_tokens", "should_cancel_msg_ids",
    ):
        setattr(plugin, key, set())
    plugin._terminating = False
    plugin.cancel_on_new_message = True
    plugin._llm_request_seq = 0
    plugin._supports_agent_done_hook = True
    plugin._timeout_task = None
    plugin.classifier = None
    return plugin


def test_each_successful_send_marks_delivery_before_after_hook():
    plugin = make_plugin()
    event = Event("test")
    calls = []

    async def send(chain):
        calls.append(chain)
        if len(calls) > 1:
            raise RuntimeError("synthetic later segment failure")

    event.send = send
    request = SimpleNamespace(conversation=None)
    token = plugin._record_llm_request_token(event, request, "room:alice", "old")

    run = asyncio.run
    run(event.send("first"))
    assert plugin._history_states[token].delivered is True
    with pytest.raises(RuntimeError):
        run(event.send("second"))
    assert plugin._history_states[token].delivered is True
    run(plugin.terminate())
    assert event.send is send


def test_first_group_turn_tracks_delivery_before_request_preparation():
    from astrbot.core.agent.runtime import AgentTurn, AgentInput, AgentPermissions
    from astrbot.core.agent.events import MessageCompleted, TurnFinished, TurnResult
    from astrbot.core.agent.output import PlainOutput

    async def scenario():
        plugin = make_plugin()
        plugin.cancel_on_new_message = False
        event = Event("hello")
        event.send = _send
        try:
            await plugin.on_waiting_llm_request(event)
            turn = AgentTurn(SimpleNamespace(id="test", runtime_name="astrbot"), AgentInput(
                event=event, permissions=AgentPermissions(),
            ))
            journal = turn.events()  # 宿主可能先开始消费事件，再进入请求钩子。
            request = ProviderRequest(prompt="hello")
            await plugin.on_llm_request(event, request)
            token = event.get_extra("_debounce_request_token")
            receipt = debounce_main.NativeReplyReceipt(None, "one")
            plugin._history_states[token].native_replies["one"] = receipt
            turn.emit(MessageCompleted(message_id="one", content=(PlainOutput(text="ok"),)))
            turn.emit(TurnFinished(result=TurnResult()))
            async for item in journal:
                if item.type == "message.completed":
                    await event.send("ok")
                    await plugin.on_after_message_sent(event)
                    assert token in plugin._history_states
            assert receipt.delivered
            assert not plugin._history_states and not plugin.pending_llm_sessions
        finally:
            await plugin.terminate()

    async def _send(chain):
        assert chain == "ok"

    asyncio.run(scenario())


def test_periodic_cleanup_releases_orphan_without_clearing_new_request(monkeypatch):
    async def scenario():
        plugin = make_plugin()
        event = Event("stale")
        key = plugin._get_debounce_key(event)
        request = ProviderRequest(prompt="stale")
        old = plugin._record_llm_request_token(event, request, key, "old")
        plugin._history_request_timestamps[old] = 0
        current = plugin._record_llm_request_token(Event("new"), ProviderRequest(), key, "new")
        try:
            from unittest.mock import AsyncMock
            with monkeypatch.context() as patch:
                patch.setattr(asyncio, "sleep", AsyncMock(side_effect=[None, asyncio.CancelledError]))
                with pytest.raises(asyncio.CancelledError):
                    await plugin._timeout_checker()
            assert set(plugin._history_states) == {current}
            assert request._debounce_history_state is None
            assert plugin.pending_llm_request_tokens[key] == current
        finally:
            await plugin.terminate()

    asyncio.run(scenario())


def test_group_key_keeps_platform_instance_without_sender():
    plugin = make_plugin()
    event = Event("test")
    event.get_sender_id = lambda: ""

    assert plugin._get_debounce_key(event) == event.unified_msg_origin


@pytest.mark.parametrize("delivery", [
    "none", "reply", "tool_notice", "saved_before_preempt", "qq_partial", "qq_after_save",
    "qq_unload", "qq_unload_after_save", "outputpro_preempt",
    "preempt_before_first_send", "preempt_then_unload_before_save", "multi_output",
    "qq_complete", "outputpro_complete", "multi_output_buffered", "qq_reasoning", "qq_mixed_reasoning",
    "clamped_before_preempt", "clamped_then_edited", "multi_output_private", "multi_output_private_complete",
    "webchat_partial", "dedup", "multi_output_group_complete",
])
def test_superseded_reply_is_excluded_without_losing_tool_history(tmp_path, delivery, monkeypatch):
    async def scenario():
        plugin = make_plugin()
        path = tmp_path / "debounce.sqlite3"
        db = SQLiteDatabase(str(path))
        await db.initialize()
        long_reply = None
        try:
            store = db.conversation_store
            metadata = await store.create(umo="test:GroupMessage:room", platform_id="test")
            cid = metadata.conversation_id
            from astrbot.core.agent.conversation_events import ConversationEventWriter

            writer = ConversationEventWriter(store, await store.read(cid), link_display=False)
            await writer.start_turn({"kind": "agent"}, event_id="old-turn")
            qq_stream = delivery.startswith("qq_")
            qq_partial = qq_stream and delivery != "qq_complete"
            buffered = delivery == "multi_output_buffered"
            multi_output = delivery.startswith("multi_output")
            private = delivery.startswith("multi_output_private")
            separate_complete = delivery in {"multi_output_private_complete", "multi_output_group_complete"}
            full_delivery = buffered or separate_complete or delivery in {"qq_complete", "outputpro_complete"}
            clamped = delivery.startswith("clamped_")
            save_first = full_delivery or clamped or delivery in {
                "webchat_partial", "dedup",
                "saved_before_preempt", "qq_after_save", "qq_unload_after_save", "outputpro_preempt",
                "preempt_before_first_send",
            }
            if qq_stream:
                from astrbot.core.platform.astr_message_event import AstrMessageEvent, streaming_response_event
                from astrbot.core.platform.sources.aiocqhttp.aiocqhttp_message_event import AiocqhttpMessageEvent
                from astrbot.core.message.message_event_result import MessageChain

                class QQEvent(Event, AiocqhttpMessageEvent):
                    def get_platform_name(self):
                        return "aiocqhttp"

                    def get_result(self):
                        return None

                async def no_send_telemetry(*_args, **_kwargs):
                    pass

                monkeypatch.setattr(AstrMessageEvent, "send_streaming", no_send_telemetry)
                event = QQEvent("OLD_QUESTION")
            else:
                event = Event("OLD_QUESTION")
            def private_event(ev):
                ev.unified_msg_origin = "test:FriendMessage:alice"
                ev.is_private_chat = lambda: True
                ev.get_result = lambda: None
                return ev

            if private or delivery == "dedup":
                private_event(event)
            tool = FunctionTool(
                name="probe", description="合成工具", parameters={"type": "object", "properties": {}},
                handler=lambda event: None,
            )
            request = ProviderRequest(
                prompt=event.message_str,
                conversation=Conversation(platform_id="test", user_id=event.unified_msg_origin, cid=cid),
                func_tool=ToolSet(tools=[tool]),
            )
            sent = []

            async def platform_send(chain):
                sent.append(chain)

            event.send = platform_send
            if delivery == "webchat_partial":
                from astrbot.core.platform.sources.webchat import webchat_event as web
                from astrbot.core.message.message_event_result import MessageChain
                from unittest.mock import AsyncMock
                class WebEvent(Event, web.WebChatMessageEvent):
                    session_id = "room"
                    unified_msg_origin = "test:GroupMessage:room"

                event = WebEvent("OLD_QUESTION")
                event.get_platform_name = lambda: "webchat"
                event.send = platform_send
                from astrbot.core.platform.astr_message_event import AstrMessageEvent
                monkeypatch.setattr(AstrMessageEvent, "send_streaming", AsyncMock())
                queue = AsyncMock(return_value=True)
                monkeypatch.setattr(web.webchat_queue_mgr, "put_back_queue", queue)
            if delivery == "dedup":
                await plugin.on_llm_request(event, request)
                token = event.get_extra("_debounce_request_token")
            else:
                token = plugin._record_llm_request_token(event, request, plugin._get_debounce_key(event), "old")
            provider = OfflineProvider()
            if clamped:
                long_reply_module = pytest.importorskip("astrna.modules.long_reply_context")
                long_reply = long_reply_module.LongReplyContextModule(logger=SimpleNamespace())
                assert long_reply.install()
                native_chat = provider.text_chat

                async def long_chat(**kwargs):
                    response = await native_chat(**kwargs)
                    if provider.calls == 2:
                        response.completion_text += "X" * long_reply_module.MAX_LONG_REPLY_CONTEXT_LENGTH
                    return response

                provider.text_chat = long_chat
            runner = ToolLoopAgentRunner()
            hooks = BaseAgentRunHooks()
            if multi_output:
                from astrbot.core.agent.events import MessageCompleted, TurnFinished, TurnResult
                from astrbot.core.agent.runtime import AgentInput, AgentPermissions, AgentTurn
                from astrbot.core.agent_output import present_turn
                from astrbot.core.message.message_event_result import MessageEventResult, ResultContentType

                turn = AgentTurn(SimpleNamespace(id=cid, runtime_name="astrbot"), AgentInput(
                    event=event, permissions=AgentPermissions(),
                ))

                native_chat = provider.text_chat

                async def text_chat(**kwargs):
                    response = await native_chat(**kwargs)
                    if provider.calls == 2:
                        response.completion_text = "FIRST_VISIBLE"
                    return response

                async def follow_up_after_first(_context, _response):
                    if provider.calls == 2:
                        assert runner.follow_up(message_text="STEERING_USER") is not None

                provider.text_chat = text_chat
                hooks.on_llm_response = follow_up_after_first
            await runner.reset(
                provider, request, ContextWrapper(context=SimpleNamespace(event=event)),
                ToolExecutor(), hooks, conversation_event_sink=writer.consume,
            )
            async for payload in runner.step_until_done(8):
                if multi_output and isinstance(payload, MessageCompleted):
                    turn.emit(payload)

            async def present_replies():
                turn.emit(TurnFinished(result=TurnResult()))
                async for chain in present_turn(turn, streaming=False, buffer_intermediate_messages=buffered):
                    result = MessageEventResult(chain=chain.chain, result_content_type=ResultContentType.LLM_RESULT)
                    event.get_result = lambda: result
                    try:
                        await event.send(result.derive(result.chain))
                    except RuntimeError as exc:
                        assert "防抖" in str(exc)
                    else:
                        await plugin.on_after_message_sent(event)
                        if len(sent) == 1 and not buffered:
                            assert token in plugin._history_states
                        if len(sent) == 1 and not full_delivery:
                            followup = Event("FOLLOWUP", message_id="next")
                            if private:
                                await plugin.on_private_message_preempt(private_event(followup))
                            else:
                                await plugin.on_waiting_llm_request(followup)
                expected = ["FIRST_VISIBLE HIDDEN_REPLY"] if buffered else ["FIRST_VISIBLE"]
                if separate_complete:
                    expected.append("HIDDEN_REPLY")
                assert [chain.get_plain_text() for chain in sent] == expected
                if full_delivery:
                    assert token not in plugin._history_states
                    assert token not in plugin._history_request_timestamps
                    assert token not in plugin.pending_llm_request_tokens.values()
                    assert request._debounce_history_state is None
                    assert event.send is platform_send
                if private:
                    assert token not in plugin.private_request_states

            if multi_output and not save_first:
                await present_replies()
            if delivery == "tool_notice":
                await event.send(SimpleNamespace(type="tool_call_result"))
            async def send_qq_stream():
                reasoning = ""
                if delivery in {"qq_reasoning", "qq_mixed_reasoning"}:
                    reasoning = "THINKING。" if delivery == "qq_reasoning" else "THINKING"

                async def chunks():
                    if reasoning:
                        yield MessageChain(type="reasoning").message(reasoning)
                    yield MessageChain().message("VISIBLE_PREFIX。")
                    await plugin.on_waiting_llm_request(Event("FOLLOWUP", message_id="next"))
                    if delivery.startswith("qq_unload"):
                        await plugin.terminate()
                    yield MessageChain().message("UNSENT_TAIL")

                stream_token = streaming_response_event.set(event)
                try:
                    await event.send_streaming(chunks(), use_fallback=True)
                finally:
                    streaming_response_event.reset(stream_token)
                assert [chain.get_plain_text() for chain in sent] == (
                    [reasoning, "VISIBLE_PREFIX。"] if delivery == "qq_reasoning"
                    else [reasoning + "VISIBLE_PREFIX。"]
                )

            if qq_partial and not save_first:
                await send_qq_stream()
            if delivery == "preempt_then_unload_before_save":
                await plugin.on_waiting_llm_request(Event("FOLLOWUP", message_id="next"))
                await plugin.terminate()
            if not save_first:
                plugin._mark_history_superseded(token)
                plugin.discard_llm_request_tokens.add(token)
            response = provider.final_response
            await plugin.on_llm_response(event, response)
            if delivery == "reply":
                plugin._history_states[token].delivered = True
            original_reply_id = writer._entries[-1]["id"] if clamped else None
            await history.save_agent_history(
                req=request, llm_response=response,
                all_messages=runner.run_context.messages, runner_stats=runner.stats,
                commit=None, writer=writer,
            )
            await writer.finish_turn("completed")
            if save_first:
                assert "HIDDEN_REPLY" in str((await store.read(cid)).messages)
                before_delivery = (await store.read(cid)).revision.leaf_event_id
                if clamped:
                    after_save = await store.read(cid)
                    assert after_save.entries[-1]["id"] == original_reply_id
                    assert after_save.messages[-1]["content"][-1]["text"] == response.completion_text
                    assert len(response.completion_text) > long_reply_module.MAX_LONG_REPLY_CONTEXT_LENGTH
                    if delivery == "clamped_then_edited":
                        await store.append(
                            cid, [], history=[*after_save.messages[:-1], {"role": "assistant", "content": "USER_EDIT"}],
                            expected_leaf=after_save.revision.leaf_event_id, origin="user",
                        )
                    await plugin.on_waiting_llm_request(Event("FOLLOWUP", message_id="next"))
                elif multi_output:
                    await present_replies()
                elif qq_partial:
                    await send_qq_stream()
                elif delivery == "qq_complete":
                    async def full_stream():
                        yield MessageChain().message("DISPLAYED_QQ")

                    stream_token = streaming_response_event.set(event)
                    try:
                        await event.send_streaming(full_stream(), use_fallback=False)
                    finally:
                        streaming_response_event.reset(stream_token)
                    assert [chain.get_plain_text() for chain in sent] == ["DISPLAYED_QQ"]
                elif delivery == "preempt_before_first_send":
                    from astrbot.core.message.components import Plain
                    from astrbot.core.message.message_event_result import MessageEventResult, ResultContentType

                    result = MessageEventResult([Plain("HIDDEN_REPLY")])
                    result.set_result_content_type(ResultContentType.LLM_RESULT)
                    event.get_result = lambda: result
                    await plugin.on_waiting_llm_request(Event("FOLLOWUP", message_id="next"))
                    with pytest.raises(RuntimeError, match="防抖"):
                        await event.send(result.derive(result.chain))
                    assert sent == []
                elif delivery.startswith("outputpro_"):
                    pytest.importorskip("astrbot_plugin_outputpro")
                    from astrbot_plugin_outputpro.core.model import GroupState, OutContext
                    from astrbot_plugin_outputpro.core.step.split import SplitStep
                    from astrbot.core.message.components import Plain
                    from astrbot.core.message.message_event_result import MessageEventResult, ResultContentType

                    result = MessageEventResult([Plain("VISIBLE_PREFIX。STALE_MIDDLE。UNSENT_TAIL。")])
                    result.set_result_content_type(ResultContentType.LLM_RESULT)
                    event.get_result = lambda: result
                    event.get_platform_name = lambda: "aiocqhttp"
                    config = SimpleNamespace(
                        split_re=re.compile(r"[。]"), split_priority={"。": 0},
                        max_length=0, max_count=3, tail_punc_re=None,
                        per_char_delay=0, min_delay=0, max_delay=0, show_typing=True,
                    )
                    step = SplitStep(SimpleNamespace(split=config, context=SimpleNamespace()))

                    async def preempt(*_args):
                        await plugin.on_waiting_llm_request(Event("FOLLOWUP", message_id="next"))

                    if not full_delivery:
                        monkeypatch.setattr(step.typing, "sleep", preempt)
                    await step.handle(OutContext(
                        event=event, chain=result.chain, is_llm=True,
                        plain="VISIBLE_PREFIX。STALE_MIDDLE。UNSENT_TAIL。", gid="room",
                        uid="alice", bid="bot", group=GroupState(gid="room"), timestamp=0,
                    ))
                    from astrbot.core.message.message_event_result import MessageChain

                    if full_delivery:
                        await event.send(result.derive(result.chain))
                        await plugin.on_after_message_sent(event)
                        assert [chain.get_plain_text() for chain in sent] == [
                            "VISIBLE_PREFIX。", "STALE_MIDDLE。", "UNSENT_TAIL。",
                        ]
                    else:
                        with pytest.raises(RuntimeError, match="防抖"):
                            await event.send(MessageChain(result.chain))
                        assert [chain.get_plain_text() for chain in sent] == ["VISIBLE_PREFIX。"]
                        assert event.get_extra("_outputpro_segment_delivery")["succeeded"] == 1
                elif delivery == "webchat_partial":
                    async def web_chunks():
                        yield MessageChain().message("VISIBLE_PREFIX")
                        await plugin.on_waiting_llm_request(Event("FOLLOWUP", message_id="next"))
                        yield MessageChain().message("UNSENT_TAIL")
                    await event.send_streaming(web_chunks())
                    assert [call.args[1]["data"] for call in queue.await_args_list
                            if call.args[1]["type"] == "plain"] == ["VISIBLE_PREFIX"]
                elif delivery == "dedup":
                    followup = private_event(Event("FOLLOWUP", message_id="next"))
                    await plugin.on_private_message_preempt(followup)
                    await plugin.on_waiting_llm_request(followup)
                    next_req = ProviderRequest(prompt=followup.message_str, contexts=(await store.read(cid)).messages,
                                               conversation=request.conversation)
                    await plugin.on_llm_request(followup, next_req)
                    assert next_req.prompt == "FOLLOWUP"
                    assert str(next_req.contexts).count("OLD_QUESTION") == 1
                else:
                    plugin._mark_history_superseded(token)
                    await plugin._exclude_saved_reply(plugin._history_states[token])
                if full_delivery:
                    await plugin.on_waiting_llm_request(Event("FOLLOWUP", message_id="next"))
                    assert (await store.read(cid)).revision.leaf_event_id == before_delivery

            projected = (await store.read(cid)).messages
            text = str(projected)
            assert "OLD_QUESTION" in text
            assert "TOOL_RESULT" in text
            assert "call-1" in text
            if multi_output:
                assert text.count("FIRST_VISIBLE") == 1
                assert "STEERING_USER" in text
            assert ("HIDDEN_REPLY" in text) is (delivery == "reply" or full_delivery)
            assert text.count("VISIBLE_PREFIX") == int(qq_partial or delivery in {"outputpro_preempt", "webchat_partial"})
            assert "UNSENT_TAIL" not in text
            assert "THINKING" not in text
            if delivery == "clamped_then_edited":
                assert projected[-1]["content"] == "USER_EDIT"
            raw = str([
                event.payload for event in await store.events(cid, event_type="message.appended")
            ])
            assert "HIDDEN_REPLY" in raw
            assert any(entry.get("tool_call_id") == "call-1" for entry in projected)
        finally:
            if long_reply is not None:
                long_reply.terminate()
            await plugin.terminate()
            await db.engine.dispose()

    asyncio.run(scenario())
