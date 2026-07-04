"""Tests for compacting oversized subagent summaries before parent injection."""

from __future__ import annotations

import json
import time
from pathlib import Path
from unittest.mock import MagicMock, patch

from tools.delegate_tool import delegate_task
from tools.delegation_summary import compact_result_entry
from tools import async_delegation as ad
from tools.process_registry import process_registry


def _make_parent() -> MagicMock:
    """Create the minimal parent mock needed by delegate_task."""
    parent = MagicMock()
    parent.base_url = "https://openrouter.ai/api/v1"
    parent.api_key = "test-key"
    parent.provider = "openrouter"
    parent.api_mode = "chat_completions"
    parent.model = "anthropic/claude-sonnet-4"
    parent.platform = "cli"
    parent.providers_allowed = None
    parent.providers_ignored = None
    parent.providers_order = None
    parent.provider_sort = None
    parent._session_db = None
    parent._delegate_depth = 0
    parent._active_children = []
    parent._active_children_lock = None
    parent._print_fn = None
    parent.tool_progress_callback = None
    parent.thinking_callback = None
    parent._memory_manager = None
    parent.session_estimated_cost_usd = 0.0
    parent.session_cost_source = "none"
    parent.session_cost_status = "unknown"
    parent.session_id = "parent-session"
    parent._current_turn_id = "turn-1"
    return parent


def _drain_one(timeout: float = 5.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if not process_registry.completion_queue.empty():
            return process_registry.completion_queue.get_nowait()
        time.sleep(0.02)
    return None


def test_compact_result_entry_writes_full_summary(tmp_path: Path, monkeypatch) -> None:
    """Long summary is replaced by a preview and stored outside context."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    entry = {"task_index": 2, "summary": "甲" * 2500}

    compact_result_entry(entry, delegation_id="deleg-test")

    assert entry["summary_compacted"] is True
    assert entry["summary_original_chars"] == 2500
    assert "Full subagent summary omitted" in entry["summary"]
    full_path = Path(entry["summary_full_path"])
    assert full_path.exists()
    assert "甲" * 100 in full_path.read_text(encoding="utf-8")
    assert str(full_path).startswith(str(tmp_path / "delegation-results"))


def test_delegate_task_compacts_long_child_summary(tmp_path: Path, monkeypatch) -> None:
    """Synchronous delegate_task JSON never injects oversized child summaries."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    long_summary = "长摘要" * 900
    parent = _make_parent()

    with (
        patch("tools.delegate_tool._build_child_agent", return_value=MagicMock()),
        patch(
            "tools.delegate_tool._run_single_child",
            return_value={
                "task_index": 0,
                "status": "completed",
                "summary": long_summary,
                "api_calls": 1,
                "duration_seconds": 1.0,
            },
        ),
    ):
        payload = json.loads(delegate_task(goal="do it", parent_agent=parent))

    result = payload["results"][0]
    assert result["summary_compacted"] is True
    assert result["summary_original_chars"] == len(long_summary)
    assert len(result["summary"]) < len(long_summary)
    assert Path(result["summary_full_path"]).exists()


def test_async_delegation_compacts_completion_summary(
    tmp_path: Path, monkeypatch
) -> None:
    """Background completion events also carry compact summaries only."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    ad._reset_for_tests()
    while not process_registry.completion_queue.empty():
        process_registry.completion_queue.get_nowait()
    long_summary = "乙" * 2500

    try:
        res = ad.dispatch_async_delegation(
            goal="async task",
            context=None,
            toolsets=None,
            role="leaf",
            model="m",
            session_key="",
            runner=lambda: {
                "status": "completed",
                "summary": long_summary,
                "api_calls": 1,
                "duration_seconds": 0.1,
                "model": "m",
            },
            max_async_children=1,
        )
        assert res["status"] == "dispatched"
        evt = _drain_one()
        assert evt is not None
        assert evt["summary_compacted"] is True
        assert evt["summary_original_chars"] == len(long_summary)
        assert len(evt["summary"]) < len(long_summary)
        assert Path(evt["summary_full_path"]).exists()
    finally:
        ad._reset_for_tests()
