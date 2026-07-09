"""Unit coverage for the Hermes Task Control Tower (L0–L3 task memory).

Exercises the durable, file-backed task store: creating an active task,
appending events + artifacts, completing (which relocates the state file to
``completed/``), redaction/truncation in the prompt renderer, project-card
read/write, and the code-worker delegation heuristic.

``HERMES_HOME`` is redirected to a per-test tempdir by the global conftest
fixture, so every test here operates on an isolated file tree.
"""

from datetime import datetime, timezone

import pytest

from agent import task_control_tower as tct


# ─── slugify / ids ────────────────────────────────────────────────────────────


def test_slugify_task_id_is_deterministic_and_safe():
    now = datetime(2026, 7, 9, 14, 30, 5, tzinfo=timezone.utc)
    tid = tct.slugify_task_id("Fix the Gateway!! bug", now=now)
    assert tid == "20260709-143005-fix-the-gateway-bug"
    # No path-traversal or unsafe characters.
    assert "/" not in tid and ".." not in tid


def test_slugify_task_id_empty_title_falls_back():
    now = datetime(2026, 1, 1, tzinfo=timezone.utc)
    tid = tct.slugify_task_id("", now=now)
    assert tid.endswith("-task")


# ─── L2 task state lifecycle ──────────────────────────────────────────────────


def test_create_task_state_writes_active_yaml():
    state = tct.create_task_state(
        "Ship control tower",
        project_id="hermes-agent",
        repo="hermes-agent",
        branch="feat/task-control-tower",
        objective="Implement four-tier task memory",
        acceptance=["tests pass", "ruff clean"],
    )
    task_id = state["task_id"]

    path = tct._active_task_path(task_id)
    assert path.is_file(), "active task YAML should exist on disk"

    reloaded = tct.load_task_state(task_id)
    assert reloaded is not None
    assert reloaded["title"] == "Ship control tower"
    assert reloaded["status"] == "active"
    assert reloaded["project_id"] == "hermes-agent"
    assert reloaded["objective"] == "Implement four-tier task memory"
    assert reloaded["acceptance"] == ["tests pass", "ruff clean"]
    # An initial "created" event is always present.
    assert reloaded["events"][0]["type"] == "created"


def test_active_file_permissions_are_conservative():
    import stat

    state = tct.create_task_state("perm check")
    path = tct._active_task_path(state["task_id"])
    mode = stat.S_IMODE(path.stat().st_mode)
    # Owner-only (0o600); no group/other bits.
    assert mode & 0o077 == 0


def test_append_event_and_artifact():
    state = tct.create_task_state("do work")
    task_id = state["task_id"]

    tct.append_task_event(task_id, "progress", "ran the suite")
    art_path = tct.write_artifact(task_id, "pytest.log", "collected 3 items\nPASSED")

    assert art_path.is_file()
    assert art_path.read_text(encoding="utf-8").startswith("collected 3 items")

    reloaded = tct.load_task_state(task_id)
    types = [e["type"] for e in reloaded["events"]]
    # created, progress, then the auto-logged artifact event.
    assert "progress" in types
    assert "artifact" in types
    assert len(reloaded["artifacts"]) == 1
    assert reloaded["artifacts"][0]["name"] == "pytest.log"
    assert reloaded["artifacts"][0]["path"] == str(art_path)


def test_append_event_missing_task_raises():
    with pytest.raises(KeyError):
        tct.append_task_event("nonexistent-task", "note", "hi")


def test_update_task_state_merges_metadata_and_protects_identity():
    state = tct.create_task_state("update me", metadata={"a": 1})
    task_id = state["task_id"]
    created_at = state["created_at"]

    updated = tct.update_task_state(
        task_id,
        next_step="write tests",
        metadata={"b": 2},
        created_at="1999",  # protected — must be ignored
        events=[],  # protected — the append-only log must survive
    )
    assert updated["next_step"] == "write tests"
    assert updated["metadata"] == {"a": 1, "b": 2}
    assert updated["task_id"] == task_id
    assert updated["created_at"] == created_at
    # The append-only event log is not clobbered by an update.
    assert updated["events"], "events must be protected from update overwrite"


def test_load_latest_active_task_picks_most_recent():
    early = datetime(2026, 1, 1, tzinfo=timezone.utc)
    late = datetime(2026, 6, 1, tzinfo=timezone.utc)
    id_a = tct.slugify_task_id("alpha", now=early)
    id_b = tct.slugify_task_id("beta", now=late)
    # create_task_state stamps updated_at at write time, so drive ordering via
    # explicit updates after creation.
    a = tct.create_task_state("alpha")
    b = tct.create_task_state("beta")
    # b updated last → it is "latest".
    tct.append_task_event(a["task_id"], "note", "touch a")
    tct.append_task_event(b["task_id"], "note", "touch b")

    latest = tct.load_latest_active_task()
    assert latest["task_id"] == b["task_id"]
    # unused deterministic ids only assert slugify stayed stable
    assert id_a != id_b


def test_complete_task_moves_to_completed():
    state = tct.create_task_state("finish me")
    task_id = state["task_id"]

    final = tct.complete_task(task_id, summary="all done")
    assert final["status"] == "completed"
    assert final["completed_at"]
    assert final["summary"] == "all done"

    # Active file gone, completed file present.
    assert not tct._active_task_path(task_id).is_file()
    assert tct._completed_task_path(task_id).is_file()

    # load_task_state still finds it (falls through to completed/).
    reloaded = tct.load_task_state(task_id)
    assert reloaded is not None and reloaded["status"] == "completed"

    # No longer counts as an active task.
    assert tct.load_latest_active_task() is None


def test_complete_missing_task_raises():
    with pytest.raises(KeyError):
        tct.complete_task("does-not-exist")


def test_list_active_tasks_public_api():
    """Gateway surfaces use the public list_active_tasks helper."""
    first = tct.create_task_state("first")
    second = tct.create_task_state("second")

    ids = [state["task_id"] for state in tct.list_active_tasks()]

    assert second["task_id"] in ids
    assert first["task_id"] in ids


def test_event_log_is_bounded():
    """Long-lived tasks keep only the latest bounded event window."""
    state = tct.create_task_state("bounded")
    task_id = state["task_id"]

    for idx in range(230):
        tct.append_task_event(task_id, "note", f"event-{idx}")

    reloaded = tct.load_task_state(task_id)
    events = reloaded["events"]
    assert len(events) == 200
    assert events[0]["message"] == "event-30"
    assert events[-1]["message"] == "event-229"


# ─── redaction ────────────────────────────────────────────────────────────────


def test_secrets_are_redacted_on_write():
    state = tct.create_task_state(
        "secret task",
        objective="use API_KEY=sk-supersecret12345 and Bearer abcdef0123456789",
    )
    task_id = state["task_id"]
    tct.write_artifact(task_id, "creds.txt", "PASSWORD=hunter2hunter2\nok")

    raw = tct._active_task_path(task_id).read_text(encoding="utf-8")
    assert "sk-supersecret12345" not in raw
    assert "REDACTED" in raw

    art_raw = (tct._artifacts_dir() / task_id / "creds.txt").read_text(encoding="utf-8")
    assert "hunter2hunter2" not in art_raw
    assert "REDACTED" in art_raw


# ─── L1 project card ──────────────────────────────────────────────────────────


def test_project_card_read_write_roundtrip():
    assert tct.load_project_card("proj-x") is None

    path = tct.write_project_card(
        "proj-x",
        {
            "name": "Project X",
            "repo": "hermes-agent",
            "goals": ["ship it"],
            "description": "the thing",
        },
    )
    assert path.is_file()

    card = tct.load_project_card("proj-x")
    assert card["name"] == "Project X"
    assert card["repo"] == "hermes-agent"
    assert card["goals"] == ["ship it"]
    created_at = card["created_at"]

    # Second write preserves created_at, refreshes updated_at.
    tct.write_project_card("proj-x", {"status": "paused"})
    card2 = tct.load_project_card("proj-x")
    assert card2["created_at"] == created_at
    assert card2["status"] == "paused"
    # Prior fields preserved on partial update.
    assert card2["name"] == "Project X"


def test_write_project_card_requires_id():
    with pytest.raises(ValueError):
        tct.write_project_card("", {"name": "x"})


# ─── prompt rendering ─────────────────────────────────────────────────────────


def test_render_prompt_empty_when_no_active_task():
    assert tct.render_task_control_prompt() == ""


def test_render_prompt_includes_task_and_truncates():
    tct.create_task_state(
        "Render prompt task",
        objective="objective text",
    )
    out = tct.render_task_control_prompt()
    assert "任务控制塔" in out
    assert "Render prompt task" in out
    # 用户当前消息优先 messaging present.
    assert "用户当前消息" in out

    # Truncation honored.
    short = tct.render_task_control_prompt(max_chars=80)
    assert len(short) <= 80 + len("\n…[task control tower truncated]")
    assert "truncated" in short


def test_render_prompt_does_not_leak_secret():
    tct.create_task_state(
        "leaky",
        objective="token TOKEN=abcdef0123456789 here",
    )
    out = tct.render_task_control_prompt()
    assert "abcdef0123456789" not in out


# ─── delegation policy ────────────────────────────────────────────────────────


def test_should_delegate_flags_code_task_metadata():
    state = tct.create_task_state("x", metadata={"code_task": True})
    should, reasons = tct.should_delegate_to_code_worker(state)
    assert should is True
    assert reasons


def test_should_delegate_on_many_files():
    state = tct.create_task_state("y")
    should, reasons = tct.should_delegate_to_code_worker(
        state, changed_files=["a.py", "b.py", "c.py", "d.py"]
    )
    assert should is True
    assert any("文件" in r for r in reasons)


def test_should_delegate_on_token_threshold():
    state = tct.create_task_state("z")
    should, _ = tct.should_delegate_to_code_worker(state, approx_tokens=500_000)
    assert should is True


def test_should_delegate_on_code_keywords():
    state = tct.create_task_state("run pytest and ruff until green")
    should, reasons = tct.should_delegate_to_code_worker(state)
    assert should is True
    assert any("代码循环" in r for r in reasons)


def test_should_not_delegate_for_simple_task():
    state = tct.create_task_state("say hello to the user")
    should, reasons = tct.should_delegate_to_code_worker(state)
    assert should is False
    assert reasons == []


def test_render_code_worker_pack():
    tct.write_project_card("hermes-agent", {"name": "Hermes", "repo": "hermes-agent"})
    state = tct.create_task_state(
        "pack task",
        project_id="hermes-agent",
        objective="do the pack",
        acceptance=["works"],
    )
    task_id = state["task_id"]
    tct.write_artifact(task_id, "big.log", "x" * 5000)

    pack = tct.render_code_worker_pack(task_id)
    assert "pack task" in pack
    assert "验收标准" in pack
    assert "big.log" in pack
    # Large log body is referenced by path, not inlined.
    assert "x" * 5000 not in pack


def test_render_code_worker_pack_unknown_task():
    assert tct.render_code_worker_pack("nope") == ""
