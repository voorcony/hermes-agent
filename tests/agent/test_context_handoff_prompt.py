"""Tests for injecting latest handoff into a fresh system prompt."""

from __future__ import annotations

from pathlib import Path

from agent.context_handoff import load_latest_context_handoff_prompt


def test_load_latest_context_handoff_prompt_returns_empty_without_file(
    tmp_path: Path, monkeypatch
):
    """No latest handoff means no prompt block and no cache churn from errors."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))

    assert load_latest_context_handoff_prompt() == ""


def test_load_latest_context_handoff_prompt_includes_verification_discipline(
    tmp_path: Path, monkeypatch
):
    """Existing handoff is loaded with instructions to verify live state first."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    handoff_dir = tmp_path / "handoffs"
    handoff_dir.mkdir()
    (handoff_dir / "latest.md").write_text(
        "# Hermes Context Handoff\n\n- Reason: `compression_aborted`\n",
        encoding="utf-8",
    )

    prompt = load_latest_context_handoff_prompt()

    assert "Previous-session handoff" in prompt
    assert "compression_aborted" in prompt
    assert "verify live git / PR / CI / deployment state" in prompt
    assert "user's live message wins" in prompt


def test_load_latest_context_handoff_prompt_truncates_large_file(
    tmp_path: Path, monkeypatch
):
    """Huge handoff markdown is capped before prompt injection."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    handoff_dir = tmp_path / "handoffs"
    handoff_dir.mkdir()
    (handoff_dir / "latest.md").write_text("x" * 100, encoding="utf-8")

    prompt = load_latest_context_handoff_prompt(max_chars=10)

    assert "[handoff truncated]" in prompt
    assert len(prompt) < 80
    assert "x" * 50 not in prompt


def test_handoff_prompt_auto_resumes_same_gateway_lane(tmp_path: Path, monkeypatch):
    """A handoff from the same gateway lane is resumable context."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    handoff_dir = tmp_path / "handoffs"
    handoff_dir.mkdir()
    (handoff_dir / "latest.json").write_text(
        '{"reason":"pre_compression","session_id":"sess-a","created_at":"now",'
        '"gateway_session_key":"qqbot:dm:42","turn_id":"turn-a"}',
        encoding="utf-8",
    )

    prompt = load_latest_context_handoff_prompt(gateway_session_key="qqbot:dm:42")

    assert "Previous-session handoff" in prompt
    assert "different conversation lane" not in prompt
    assert "qqbot:dm:42" in prompt
    assert "turn-a" in prompt


def test_handoff_prompt_does_not_auto_resume_different_gateway_lane(
    tmp_path: Path, monkeypatch
):
    """A handoff from another lane is only a pointer, not resumable context."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    handoff_dir = tmp_path / "handoffs"
    handoff_dir.mkdir()
    (handoff_dir / "latest.json").write_text(
        '{"reason":"pre_compression","session_id":"sess-a","created_at":"now",'
        '"gateway_session_key":"qqbot:dm:old","turn_id":"turn-a"}',
        encoding="utf-8",
    )

    prompt = load_latest_context_handoff_prompt(gateway_session_key="qqbot:dm:new")

    assert "different conversation lane" in prompt
    assert "Do not auto-resume" in prompt
    assert "qqbot:dm:old" in prompt
    assert "qqbot:dm:new" in prompt
