"""Busy text-mode behavior for gateway active sessions."""

from types import SimpleNamespace

import pytest

from gateway.config import Platform
from gateway.platforms.base import MessageEvent, MessageType
from gateway.run import GatewayRunner
from gateway.session import SessionSource


class _AckAdapter:
    def __init__(self):
        self._pending_messages = {}
        self.sent = []

    async def _send_with_retry(self, **kwargs):
        self.sent.append(kwargs)
        return SimpleNamespace(success=True, message_id="ack-1")


class _FakeAgent:
    def __init__(self):
        self.interrupted_with = None

    def get_activity_summary(self):
        return {
            "api_call_count": 3,
            "max_iterations": 90,
            "current_tool": "terminal",
        }

    def interrupt(self, text):
        self.interrupted_with = text


@pytest.mark.asyncio
async def test_busy_text_queue_sends_ack_instead_of_silent_fallback(monkeypatch):
    """Status probes like '还没好？' should be acknowledged while queued."""
    runner = GatewayRunner.__new__(GatewayRunner)
    adapter = _AckAdapter()
    session_key = "agent:main:qqbot:dm:user-1"

    runner.adapters = {Platform.QQBOT: adapter}
    runner._running_agents = {session_key: _FakeAgent()}
    runner._running_agents_ts = {session_key: 0}
    runner._busy_input_mode = "queue"
    runner._busy_text_mode = "queue"
    runner._busy_ack_ts = {}
    runner._draining = False
    runner._queued_events = {}
    runner._is_user_authorized = lambda source: True
    runner._reply_anchor_for_event = lambda event: event.message_id
    runner._thread_metadata_for_source = lambda source, reply_anchor: {
        "reply_anchor": reply_anchor
    }
    runner._agent_has_active_subagents = lambda agent: False

    # Keep the test focused on busy ack behavior, not display config/onboarding IO.
    monkeypatch.setattr(
        "gateway.display_config.resolve_display_setting",
        lambda *args, **kwargs: True,
    )
    monkeypatch.setenv("HERMES_GATEWAY_BUSY_ACK_ENABLED", "true")

    event = MessageEvent(
        text="还没好？",
        message_type=MessageType.TEXT,
        source=SessionSource(
            platform=Platform.QQBOT,
            user_id="user-1",
            chat_id="user-1",
            chat_type="dm",
        ),
        message_id="msg-1",
    )

    handled = await runner._handle_active_session_busy_message(event, session_key)

    assert handled is True
    assert adapter.sent
    assert "Queued for the next turn" in adapter.sent[0]["content"]
    assert "running: terminal" in adapter.sent[0]["content"]
    assert adapter._pending_messages[session_key].text == "还没好？"


@pytest.mark.asyncio
async def test_busy_text_uses_interrupt_when_text_mode_not_explicitly_queue(monkeypatch):
    """Config busy_input_mode=interrupt should not be shadowed by legacy defaults."""
    runner = GatewayRunner.__new__(GatewayRunner)
    adapter = _AckAdapter()
    agent = _FakeAgent()
    session_key = "agent:main:qqbot:dm:user-1"

    runner.adapters = {Platform.QQBOT: adapter}
    runner._running_agents = {session_key: agent}
    runner._running_agents_ts = {session_key: 0}
    runner._busy_input_mode = "interrupt"
    runner._busy_ack_ts = {}
    runner._draining = False
    runner._queued_events = {}
    runner._is_user_authorized = lambda source: True
    runner._reply_anchor_for_event = lambda event: event.message_id
    runner._thread_metadata_for_source = lambda source, reply_anchor: {
        "reply_anchor": reply_anchor
    }
    runner._agent_has_active_subagents = lambda running_agent: False

    monkeypatch.setattr(
        "gateway.display_config.resolve_display_setting",
        lambda *args, **kwargs: False,
    )
    monkeypatch.setenv("HERMES_GATEWAY_BUSY_ACK_ENABLED", "true")

    event = MessageEvent(
        text="继续上一个会话",
        message_type=MessageType.TEXT,
        source=SessionSource(
            platform=Platform.QQBOT,
            user_id="user-1",
            chat_id="user-1",
            chat_type="dm",
        ),
        message_id="msg-2",
    )

    handled = await runner._handle_active_session_busy_message(event, session_key)

    assert handled is True
    assert agent.interrupted_with == "继续上一个会话"
    assert adapter._pending_messages[session_key].text == "继续上一个会话"
    assert adapter.sent
    assert "Interrupting current task" in adapter.sent[0]["content"]
