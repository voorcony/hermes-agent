"""Regression tests for in-place compression continuation behavior."""

from __future__ import annotations

import os
import sqlite3
from pathlib import Path
from unittest.mock import MagicMock, patch

from hermes_state import SessionDB


def _build_in_place_agent(db: SessionDB, session_id: str):
    """Build an agent wired to a real SessionDB with in-place compression enabled."""
    with patch.dict(os.environ, {"OPENROUTER_API_KEY": "test-key"}):
        from run_agent import AIAgent

        agent = AIAgent(
            api_key="test-key",
            base_url="https://openrouter.ai/api/v1",
            model="test/model",
            platform="qqbot",
            quiet_mode=True,
            session_db=db,
            session_id=session_id,
            skip_context_files=True,
            skip_memory=True,
        )

    compressor = MagicMock()
    compressor.compress.return_value = [
        {"role": "user", "content": "[CONTEXT COMPACTION] summary"},
        {"role": "user", "content": "tail"},
    ]
    compressor.compression_count = 1
    compressor.last_prompt_tokens = 0
    compressor.last_completion_tokens = 0
    compressor._last_summary_error = None
    compressor._last_compress_aborted = False
    compressor._last_summary_auth_failure = False
    compressor._last_aux_model_failure_model = None
    compressor._last_aux_model_failure_error = None
    agent.context_compressor = compressor
    agent.compression_in_place = True
    return agent


def test_in_place_compression_keeps_same_session_id(tmp_path: Path) -> None:
    """Compression should compact the live session without requiring a new chat."""
    db = SessionDB(db_path=tmp_path / "state.db")
    session_id = "QQ_DM_LONG_CONTEXT"
    db.create_session(session_id, source="qqbot")
    agent = _build_in_place_agent(db, session_id)

    compressed, _system_prompt = agent._compress_context(
        [{"role": "user", "content": f"m{i}"} for i in range(24)],
        "sys",
        approx_tokens=120_000,
    )

    assert agent.session_id == session_id
    assert getattr(agent, "_last_compaction_in_place") is True
    assert db.get_session(session_id) is not None
    with sqlite3.connect(tmp_path / "state.db") as conn:
        children = conn.execute(
            "SELECT id FROM sessions WHERE parent_session_id = ?",
            (session_id,),
        ).fetchall()
    assert children == []
    assert compressed[0]["content"].startswith("[CONTEXT COMPACTION]")
