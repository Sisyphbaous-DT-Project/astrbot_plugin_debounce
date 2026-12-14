"""私聊抢占生命周期的无网络回归测试。"""

import asyncio
import sys
import types
from types import SimpleNamespace

import pytest


if "onnxruntime" not in sys.modules:
    onnxruntime = types.ModuleType("onnxruntime")
    onnxruntime.InferenceSession = object
    sys.modules["onnxruntime"] = onnxruntime

if "transformers" not in sys.modules:
    transformers = types.ModuleType("transformers")
    transformers.AutoTokenizer = object
    sys.modules["transformers"] = transformers

from astrbot.api.message_components import Image, Plain
from astrbot.core.message.message_event_result import ResultContentType
from astrbot.core.platform.message_type import MessageType
from astrbot.core.pipeline.process_stage.follow_up import (
    register_active_runner,
    try_capture_follow_up,
    unregister_active_runner,
)
from astrbot.core.star.star_handler import star_handlers_registry

import main as debounce_main


class FakeEvent:
    def __init__(
        self,
        text: str,
        msg_id: str,
        umo: str = "test-platform:FriendMessage:alice",
        private: bool = True,
        components=None,
        raw_text: str | None = None,
    ):
        if components is None:
            components = [Plain(text)]
        self.message_str = text
        self.unified_msg_origin = umo
        self.private = private
        self.is_at_or_wake_command = True
        self._extras = {}
        self._result = None
        self.message_obj = SimpleNamespace(
            session_id="alice",
            message_id=msg_id,
            message=components,
            message_str=raw_text if raw_text is not None else text,
            sender=SimpleNamespace(user_id="alice"),
        )

    def is_private_chat(self):
        return self.private

    def get_sender_id(self):
        return "alice"

    def get_group_id(self):
        return "group" if not self.private else ""

    def get_platform_name(self):
        return "test-platform"

    def get_platform_id(self):
        return "test-platform"

    def set_extra(self, key, value):
        self._extras[key] = value

    def get_extra(self, key=None, default=None):
        if key is None:
            return self._extras
        return self._extras.get(key, default)

    def set_result(self, result):
        self._result = result

    def get_result(self):
        return self._result

    def stop_event(self):
        self._extras["stopped"] = True


class FakeResponse:
    def __init__(self, text="旧回复"):
        self.role = "assistant"
        self.completion_text = text
        self.result_chain = SimpleNamespace(chain=[Plain(text)])
        self.reasoning_content = "思考"
        self.reasoning_signature = "signature"
        self.tools_call_name = ["tool"]
        self.tools_call_args = [{}]
        self.tools_call_ids = ["call"]
        self.tools_call_extra_content = {"tool": "value"}


class FakeRegistry:
    def __init__(self, events, result=1, error=None):
        self.events = events
        self.result = result
        self.error = error
        self.calls = []

    def request_agent_stop_all(self, umo, exclude=None):
        self.calls.append((umo, exclude))
        if self.error:
            raise self.error
        for event in self.events:
            if event is not exclude and event.unified_msg_origin == umo:
                event.set_extra("agent_stop_requested", True)
        return self.result


def make_plugin():
    plugin = debounce_main.DebouncePlugin.__new__(debounce_main.DebouncePlugin)
    plugin.config = {
        "enabled": True,
        "usage_scope": "both",
        "sentence_debounce_enabled": False,
        "cancel_on_new_message": True,
        "timeout_seconds": 30,
    }
    plugin.buffers = {}
    plugin.waiting_sessions = set()
    plugin.monitor_tasks = {}
    plugin.skip_debounce_msg_ids = set()
    plugin.skip_debounce_msg_timestamps = {}
    plugin.cancel_on_new_message = True
    plugin.qq_bypass_user_ids = set()
    plugin.pending_llm_sessions = set()
    plugin._llm_request_seq = 0
    plugin.pending_llm_request_tokens = {}
    plugin.pending_llm_request_timestamps = {}
    plugin.private_request_states = {}
    plugin._supports_agent_done_hook = hasattr(debounce_main.filter, "on_agent_done")
    plugin.discard_llm_request_tokens = set()
    plugin.discard_llm_request_token_timestamps = {}
    plugin.waiting_msg_ids = {}
    plugin.should_cancel_msg_ids = set()
    plugin.should_cancel_msg_timestamps = {}
    plugin.classifier = None
    plugin._timeout_task = None
    plugin._terminating = False
    return plugin


def record_private_request(plugin, event, conversation=None):
    request = SimpleNamespace(prompt=event.message_str, conversation=conversation)
    token = plugin._record_llm_request_token(
        event,
        request,
        plugin._get_debounce_key(event),
        event.message_obj.message_id,
    )
    return token, request


@pytest.mark.asyncio
async def test_private_message_preempts_before_follow_up_and_stops_old_agent(monkeypatch):
    plugin = make_plugin()
    old_event = FakeEvent("第一句", "old")
    token, _ = record_private_request(plugin, old_event, conversation=object())
    registry = FakeRegistry([old_event])
    monkeypatch.setattr(debounce_main, "active_event_registry", registry)

    context_compression_finished = asyncio.Event()
    output_limit_finished = asyncio.Event()

    async def context_compression_task():
        while not old_event.get_extra("agent_stop_requested", False):
            await asyncio.sleep(0)
        context_compression_finished.set()

    async def output_limit_task():
        while not old_event.get_extra("agent_stop_requested", False):
            await asyncio.sleep(0)
        output_limit_finished.set()

    compression_task = asyncio.create_task(context_compression_task())
    output_limit_task_handle = asyncio.create_task(output_limit_task())
    new_event = FakeEvent("第二句", "new")
    await plugin.on_private_message_preempt(new_event)
    await asyncio.wait_for(context_compression_finished.wait(), timeout=1)
    await asyncio.wait_for(output_limit_finished.wait(), timeout=1)
    await compression_task
    await output_limit_task_handle

    state = plugin.private_request_states[token]
    assert state.superseded is True
    assert token in plugin.discard_llm_request_tokens
    assert registry.calls == [(new_event.unified_msg_origin, new_event)]


@pytest.mark.asyncio
async def test_early_preemption_prevents_astrbot_follow_up_capture(monkeypatch):
    plugin = make_plugin()
    old_event = FakeEvent("第一句", "old")
    record_private_request(plugin, old_event, conversation=object())
    monkeypatch.setattr(debounce_main, "active_event_registry", FakeRegistry([old_event]))

    class FakeRunner:
        def __init__(self):
            self.run_context = SimpleNamespace(context=SimpleNamespace(event=old_event))
            self.follow_up_called = False
            self.stop_requested = False

        def request_stop(self):
            self.stop_requested = True

        def follow_up(self, message_text):
            self.follow_up_called = True
            return None

    runner = FakeRunner()
    register_active_runner(old_event.unified_msg_origin, runner)
    try:
        new_event = FakeEvent("第二句", "new")
        await plugin.on_private_message_preempt(new_event)
        assert try_capture_follow_up(new_event) is None
        assert runner.follow_up_called is False
    finally:
        unregister_active_runner(old_event.unified_msg_origin, runner)


@pytest.mark.asyncio
async def test_superseded_private_response_is_hidden_and_does_not_persist_history(monkeypatch):
    plugin = make_plugin()
    old_event = FakeEvent("第一句", "old")
    conversation = object()
    token, request = record_private_request(plugin, old_event, conversation=conversation)
    monkeypatch.setattr(debounce_main, "active_event_registry", FakeRegistry([old_event]))

    await plugin.on_private_message_preempt(FakeEvent("第二句", "new"))
    response = FakeResponse()
    await plugin.on_llm_response(old_event, response)

    assert response.completion_text == ""
    assert response.result_chain.chain == []
    assert request.conversation is conversation

    await plugin.on_agent_done_history(old_event, None, response)

    assert request.conversation is None
    assert token not in plugin.private_request_states
    assert plugin._get_buffer(old_event.unified_msg_origin).messages == []


@pytest.mark.asyncio
async def test_response_preempted_between_hooks_cannot_materialize_old_reply(monkeypatch):
    plugin = make_plugin()
    old_event = FakeEvent("第一句", "old")
    token, request = record_private_request(plugin, old_event, conversation=object())
    monkeypatch.setattr(debounce_main, "active_event_registry", FakeRegistry([old_event]))
    response = FakeResponse("旧答案")

    await plugin.on_llm_response(old_event, response)
    await plugin.on_private_message_preempt(FakeEvent("第二句", "new"))
    await plugin.on_agent_done_history(old_event, None, response)

    assert response.completion_text == ""
    assert response.result_chain.chain == []
    assert response.reasoning_content is None
    assert request.conversation is None
    assert token not in plugin.private_request_states


@pytest.mark.asyncio
async def test_legacy_response_fallback_discards_late_preempted_response(monkeypatch):
    plugin = make_plugin()
    plugin._supports_agent_done_hook = False
    old_event = FakeEvent("第一句", "old")
    token, _ = record_private_request(plugin, old_event, conversation=object())
    monkeypatch.setattr(debounce_main, "active_event_registry", FakeRegistry([old_event]))
    response = FakeResponse("旧答案")

    await plugin.on_llm_response(old_event, response)
    await plugin.on_private_message_preempt(FakeEvent("第二句", "new"))
    await plugin.on_llm_response_history_fallback(old_event, response)

    assert response.completion_text == ""
    assert response.result_chain.chain == []
    assert token not in plugin.private_request_states


def test_private_preempt_filter_requires_message_to_be_naturally_woken():
    class WakingEvent:
        def __init__(self, naturally_woken):
            self.is_at_or_wake_command = naturally_woken

        def get_message_type(self):
            return MessageType.FRIEND_MESSAGE

    handler = next(
        item
        for item in star_handlers_registry
        if item.handler is debounce_main.DebouncePlugin.on_private_message_preempt
    )

    assert all(filter_.filter(WakingEvent(True), {}) for filter_ in handler.event_filters)
    assert not all(filter_.filter(WakingEvent(False), {}) for filter_ in handler.event_filters)


@pytest.mark.asyncio
async def test_private_request_remains_active_until_final_send_then_clears_buffer():
    plugin = make_plugin()
    event = FakeEvent("完整消息", "msg")
    token, _ = record_private_request(plugin, event, conversation=object())
    plugin._get_buffer(event.unified_msg_origin).add("完整消息", event)

    await plugin.on_llm_response(event, FakeResponse("正常回复"))
    assert plugin.private_request_states[token].phase == "response_ready"
    assert plugin.pending_llm_request_tokens[event.unified_msg_origin] == token

    event.set_result(SimpleNamespace(chain=[Plain("正常回复")], async_stream=None))
    await plugin.on_decorating_result(event)
    assert plugin.private_request_states[token].phase == "decorating"

    await plugin.on_after_message_sent(event)
    assert token not in plugin.private_request_states
    assert event.unified_msg_origin not in plugin.pending_llm_request_tokens
    assert plugin._get_buffer(event.unified_msg_origin).messages == []


@pytest.mark.asyncio
async def test_late_private_message_suppresses_response_ready_result(monkeypatch):
    plugin = make_plugin()
    old_event = FakeEvent("第一句", "old")
    conversation = object()
    token, request = record_private_request(plugin, old_event, conversation=conversation)
    monkeypatch.setattr(debounce_main, "active_event_registry", FakeRegistry([old_event]))

    await plugin.on_llm_response(old_event, FakeResponse("旧答案"))
    old_event.set_result(SimpleNamespace(chain=[Plain("旧答案")], async_stream=None))
    await plugin.on_private_message_preempt(FakeEvent("第二句", "new"))

    assert plugin.private_request_states[token].superseded is True
    assert old_event.get_result().chain == []
    assert request.conversation is None


@pytest.mark.asyncio
async def test_commands_automated_and_media_messages_do_not_enter_hard_preemption(monkeypatch):
    plugin = make_plugin()
    old_event = FakeEvent("第一句", "old")
    record_private_request(plugin, old_event, conversation=object())
    plugin._get_buffer(old_event.unified_msg_origin).add("第一句", old_event)
    registry = FakeRegistry([old_event])
    monkeypatch.setattr(debounce_main, "active_event_registry", registry)

    command = FakeEvent("stop", "command", raw_text="/stop")
    await plugin.on_private_message_preempt(command)
    assert registry.calls == []
    assert plugin._get_buffer(old_event.unified_msg_origin).messages == []

    automated = FakeEvent("主动消息", "proactive")
    automated.set_extra("action_type", "proactive")
    await plugin.on_private_message_preempt(automated)

    media = FakeEvent("带图", "media", components=[object()])
    await plugin.on_private_message_preempt(media)
    assert registry.calls == []

    group_event = FakeEvent("群消息", "group", private=False)
    assert plugin._is_private_hard_preempt_candidate(group_event) is False


@pytest.mark.asyncio
async def test_slash_command_remains_a_chat_boundary_in_later_hooks(monkeypatch):
    plugin = make_plugin()
    old_event = FakeEvent("第一句", "old")
    old_token, _ = record_private_request(plugin, old_event, conversation=object())
    plugin._get_buffer(old_event.unified_msg_origin).add("第一句", old_event)
    plugin.waiting_msg_ids[old_event.unified_msg_origin] = "queued"
    registry = FakeRegistry([old_event])
    monkeypatch.setattr(debounce_main, "active_event_registry", registry)

    command = FakeEvent("reset", "command", raw_text="/reset")
    request = SimpleNamespace(prompt="/reset", conversation=object())
    await plugin.on_private_message_preempt(command)
    await plugin.on_waiting_llm_request(command)
    await plugin.on_llm_request(command, request)

    assert registry.calls == []
    assert old_token not in plugin.discard_llm_request_tokens
    assert plugin.waiting_msg_ids.get(command.unified_msg_origin) is None
    assert command.get_extra("_debounce_request_token") is None
    assert plugin._get_buffer(command.unified_msg_origin).messages == []


@pytest.mark.asyncio
async def test_zero_stop_result_is_retried_once_from_waiting_hook(monkeypatch):
    plugin = make_plugin()
    old_event = FakeEvent("第一句", "old")
    record_private_request(plugin, old_event, conversation=object())
    registry = FakeRegistry([old_event], result=0)
    monkeypatch.setattr(debounce_main, "active_event_registry", registry)

    new_event = FakeEvent("第二句", "new")
    await plugin.on_private_message_preempt(new_event)
    await plugin.on_waiting_llm_request(new_event)
    await plugin.on_waiting_llm_request(new_event)

    assert len(registry.calls) == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("message_count", [2, 3, 10])
async def test_disabled_sentence_debounce_keeps_unlimited_message_merge(message_count):
    plugin = make_plugin()
    prompts = []
    for index in range(message_count):
        text = f"消息{index + 1}"
        event = FakeEvent(text, f"msg-{index}")
        request = SimpleNamespace(prompt=text, conversation=object())
        await plugin.on_llm_request(event, request)
        prompts.append(request.prompt)

    assert prompts[-1] == " ".join(f"消息{index + 1}" for index in range(message_count))


@pytest.mark.asyncio
async def test_missing_stop_api_keeps_discard_fallback(monkeypatch):
    plugin = make_plugin()
    old_event = FakeEvent("第一句", "old")
    token, _ = record_private_request(plugin, old_event, conversation=object())
    monkeypatch.setattr(debounce_main, "active_event_registry", None)

    await plugin.on_private_message_preempt(FakeEvent("第二句", "new"))

    assert plugin.private_request_states[token].superseded is True
    assert token in plugin.discard_llm_request_tokens


@pytest.mark.asyncio
async def test_stop_error_keeps_discard_fallback(monkeypatch):
    plugin = make_plugin()
    old_event = FakeEvent("第一句", "old")
    token, _ = record_private_request(plugin, old_event, conversation=object())
    monkeypatch.setattr(
        debounce_main,
        "active_event_registry",
        FakeRegistry([old_event], error=RuntimeError("registry unavailable")),
    )

    await plugin.on_private_message_preempt(FakeEvent("第二句", "new"))

    state = plugin.private_request_states[token]
    assert state.superseded is True
    assert state.stop_retry_needed is True
    assert token in plugin.discard_llm_request_tokens


@pytest.mark.asyncio
async def test_disabled_plugin_and_cancel_switch_do_not_preempt(monkeypatch):
    plugin = make_plugin()
    old_event = FakeEvent("第一句", "old")
    record_private_request(plugin, old_event, conversation=object())
    registry = FakeRegistry([old_event])
    monkeypatch.setattr(debounce_main, "active_event_registry", registry)

    plugin.config["enabled"] = False
    await plugin.on_private_message_preempt(FakeEvent("第二句", "disabled"))
    assert registry.calls == []

    plugin.config["enabled"] = True
    plugin.cancel_on_new_message = False
    await plugin.on_private_message_preempt(FakeEvent("第三句", "cancel-off"))
    assert registry.calls == []


@pytest.mark.asyncio
async def test_old_send_callback_cannot_clear_newer_private_request_buffer():
    plugin = make_plugin()
    old_event = FakeEvent("第一句", "old")
    old_token, _ = record_private_request(plugin, old_event, conversation=object())
    plugin._get_buffer(old_event.unified_msg_origin).add("第一句", old_event)

    new_event = FakeEvent("第二句", "new")
    new_token, _ = record_private_request(plugin, new_event, conversation=object())
    plugin._get_buffer(new_event.unified_msg_origin).add("第二句", new_event)

    await plugin.on_after_message_sent(old_event)

    assert old_token not in plugin.private_request_states
    assert new_token in plugin.private_request_states
    assert plugin.pending_llm_request_tokens[new_event.unified_msg_origin] == new_token
    assert plugin._get_buffer(new_event.unified_msg_origin).get_full_text() == "第一句 第二句"


@pytest.mark.asyncio
async def test_empty_decorated_result_releases_token_but_keeps_buffer():
    plugin = make_plugin()
    event = FakeEvent("第一句", "empty-result")
    token, _ = record_private_request(plugin, event, conversation=object())
    plugin._get_buffer(event.unified_msg_origin).add("第一句", event)
    event.set_result(SimpleNamespace(chain=[Plain("   ")], async_stream=None))

    await plugin.on_decorating_result(event)

    assert token not in plugin.private_request_states
    assert event.unified_msg_origin not in plugin.pending_llm_request_tokens
    assert plugin._get_buffer(event.unified_msg_origin).get_full_text() == "第一句"


@pytest.mark.asyncio
async def test_invalid_media_result_releases_token_but_keeps_buffer():
    plugin = make_plugin()
    event = FakeEvent("第一句", "invalid-media")
    token, _ = record_private_request(plugin, event, conversation=object())
    plugin._get_buffer(event.unified_msg_origin).add("第一句", event)
    event.set_result(SimpleNamespace(chain=[Image(file=None)], async_stream=None))

    await plugin.on_decorating_result(event)

    assert token not in plugin.private_request_states
    assert event.unified_msg_origin not in plugin.pending_llm_request_tokens
    assert plugin._get_buffer(event.unified_msg_origin).get_full_text() == "第一句"


@pytest.mark.asyncio
async def test_streaming_finish_releases_token_and_clears_buffer():
    plugin = make_plugin()
    event = FakeEvent("第一句", "stream-finish")
    token, _ = record_private_request(plugin, event, conversation=object())
    plugin._get_buffer(event.unified_msg_origin).add("第一句", event)
    event.set_result(
        SimpleNamespace(
            chain=[Plain("流式回复")],
            async_stream=None,
            result_content_type=ResultContentType.STREAMING_FINISH,
        )
    )

    await plugin.on_decorating_result(event)

    assert token not in plugin.private_request_states
    assert event.unified_msg_origin not in plugin.pending_llm_request_tokens
    assert plugin._get_buffer(event.unified_msg_origin).messages == []


@pytest.mark.asyncio
async def test_streaming_finished_marker_releases_token_and_clears_buffer():
    plugin = make_plugin()
    event = FakeEvent("第一句", "stream-marker")
    token, _ = record_private_request(plugin, event, conversation=object())
    plugin._get_buffer(event.unified_msg_origin).add("第一句", event)
    event.set_extra("_streaming_finished", True)
    event.set_result(SimpleNamespace(chain=[Plain("不会重复发送")], async_stream=None))

    await plugin.on_decorating_result(event)

    assert token not in plugin.private_request_states
    assert event.unified_msg_origin not in plugin.pending_llm_request_tokens
    assert plugin._get_buffer(event.unified_msg_origin).messages == []


@pytest.mark.asyncio
async def test_direct_tool_duplicate_releases_token_and_clears_buffer():
    plugin = make_plugin()
    event = FakeEvent("第一句", "direct-duplicate")
    token, _ = record_private_request(plugin, event, conversation=object())
    plugin._get_buffer(event.unified_msg_origin).add("第一句", event)
    event.set_extra(
        "_send_message_to_user_current_session_plain_texts",
        ["已经直发的回复"],
    )
    event.set_result(
        SimpleNamespace(
            chain=[Plain("已经直发的回复")],
            async_stream=None,
            get_plain_text=lambda: "已经直发的回复",
        )
    )

    await plugin.on_decorating_result(event)

    assert token not in plugin.private_request_states
    assert event.unified_msg_origin not in plugin.pending_llm_request_tokens
    assert plugin._get_buffer(event.unified_msg_origin).messages == []


@pytest.mark.asyncio
async def test_direct_tool_different_text_keeps_state_until_normal_send():
    plugin = make_plugin()
    event = FakeEvent("第一句", "direct-different")
    token, _ = record_private_request(plugin, event, conversation=object())
    plugin._get_buffer(event.unified_msg_origin).add("第一句", event)
    event.set_extra(
        "_send_message_to_user_current_session_plain_texts",
        ["工具发送的提示"],
    )
    event.set_result(
        SimpleNamespace(
            chain=[Plain("最终正常回复")],
            async_stream=None,
            get_plain_text=lambda: "最终正常回复",
        )
    )

    await plugin.on_decorating_result(event)

    assert token in plugin.private_request_states
    assert plugin.pending_llm_request_tokens[event.unified_msg_origin] == token
    assert plugin._get_buffer(event.unified_msg_origin).get_full_text() == "第一句"


@pytest.mark.asyncio
async def test_superseded_stream_finish_cannot_clear_new_request_buffer():
    plugin = make_plugin()
    old_event = FakeEvent("第一句", "old-stream")
    old_token, _ = record_private_request(plugin, old_event, conversation=object())
    plugin._get_buffer(old_event.unified_msg_origin).add("第一句", old_event)
    plugin._mark_private_request_superseded(plugin.private_request_states[old_token])

    new_event = FakeEvent("第二句", "new-stream")
    new_token, _ = record_private_request(plugin, new_event, conversation=object())
    plugin._get_buffer(new_event.unified_msg_origin).add("第二句", new_event)
    old_event.set_result(
        SimpleNamespace(
            chain=[Plain("旧流式回复")],
            async_stream=None,
            result_content_type=ResultContentType.STREAMING_FINISH,
        )
    )

    await plugin.on_decorating_result(old_event)

    assert old_token not in plugin.private_request_states
    assert new_token in plugin.private_request_states
    assert plugin.pending_llm_request_tokens[new_event.unified_msg_origin] == new_token
    assert plugin._get_buffer(new_event.unified_msg_origin).get_full_text() == "第一句 第二句"


@pytest.mark.asyncio
async def test_private_preemption_is_isolated_by_unified_message_origin(monkeypatch):
    plugin = make_plugin()
    first_event = FakeEvent("甲的消息", "first", umo="platform:FriendMessage:alice")
    first_token, _ = record_private_request(plugin, first_event, conversation=object())
    registry = FakeRegistry([first_event])
    monkeypatch.setattr(debounce_main, "active_event_registry", registry)

    await plugin.on_private_message_preempt(
        FakeEvent("乙的消息", "other", umo="platform:FriendMessage:bob")
    )

    assert registry.calls == []
    assert plugin.private_request_states[first_token].superseded is False


@pytest.mark.asyncio
async def test_terminate_suppresses_history_of_superseded_private_request():
    plugin = make_plugin()
    old_event = FakeEvent("第一句", "old")
    conversation = object()
    token, request = record_private_request(plugin, old_event, conversation=conversation)
    plugin._mark_private_request_superseded(plugin.private_request_states[token])

    await plugin.terminate()

    assert request.conversation is None
    assert plugin.private_request_states == {}
