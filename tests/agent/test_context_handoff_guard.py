"""Tests for the near-full-context handoff stop guard."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

from agent.context_handoff_guard import (
    maybe_stop_for_context_handoff,
    should_stop_for_context_handoff,
)


def _agent(*, context_length: int = 1000, ratio: float = 0.70) -> SimpleNamespace:
    """Build a minimal agent-like object for handoff guard tests."""
    return SimpleNamespace(
        session_id="sess-stop",
        model="test/model",
        provider="test-provider",
        platform="qqbot",
        context_handoff_stop_ratio=ratio,
        context_compressor=SimpleNamespace(context_length=context_length),
        _context_handoff_stop_triggered=False,
        _gateway_session_key="qq:chat",
        _current_turn_id="turn-stop",
        _todo_store=SimpleNamespace(format_for_injection=lambda: "TODO: continue PR1"),
    )


def test_should_stop_for_context_handoff_uses_configured_seventy_percent() -> None:
    """The guard fires when prompt tokens reach the configured 70% band."""
    agent = _agent(context_length=1000, ratio=0.70)

    assert should_stop_for_context_handoff(agent, 699) is False
    assert should_stop_for_context_handoff(agent, 700) is True


def test_maybe_stop_for_context_handoff_writes_handoff_and_message(
    tmp_path: Path, monkeypatch
) -> None:
    """Near-full context writes latest handoff and returns a Chinese stop prompt."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    agent = _agent(context_length=1000, ratio=0.70)
    messages = [
        {"role": "user", "content": "继续实现训练数据 PR1"},
        {"role": "assistant", "content": "正在改投影器"},
    ]

    decision = maybe_stop_for_context_handoff(
        agent,
        messages,
        prompt_tokens=970,
        focus_topic="训练数据 PR1",
    )

    assert decision is not None
    assert "上下文只剩最后" in decision.message
    assert "继续上一个会话的任务" in decision.message
    assert agent._context_handoff_stop_triggered is True
    payload = json.loads((tmp_path / "handoffs" / "latest.json").read_text())
    assert payload["reason"] == "context_stop_5_percent_remaining"
    assert payload["approx_tokens"] == 970
    assert payload["focus_topic"] == "训练数据 PR1"
    assert payload["todo_snapshot"] == "TODO: continue PR1"


def test_maybe_stop_for_context_handoff_ignores_estimate_or_unknown_context(
    tmp_path: Path, monkeypatch
) -> None:
    """No handoff is written without a real token count and known context length."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    agent = _agent(context_length=0, ratio=0.95)

    assert maybe_stop_for_context_handoff(agent, [], prompt_tokens=999999) is None
    assert not (tmp_path / "handoffs" / "latest.json").exists()
