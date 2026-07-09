"""Tests for the /task gateway slash command (Task Control Tower).

Drives ``GatewayRunner._handle_task_command`` directly with synthetic
``MessageEvent``s. ``HERMES_HOME`` is a per-test tempdir (global conftest
fixture), so the handler reads/writes a real, isolated task tree.
"""

import pytest

from gateway.config import Platform
from gateway.platforms.base import MessageEvent
from gateway.session import SessionSource

from agent import task_control_tower as tct


def _make_event(text: str) -> MessageEvent:
    source = SessionSource(
        platform=Platform.TELEGRAM,
        user_id="12345",
        chat_id="67890",
        user_name="tester",
    )
    return MessageEvent(text=text, source=source)


def _make_runner():
    from gateway.run import GatewayRunner

    runner = object.__new__(GatewayRunner)
    runner._session_key_for_source = lambda source: "telegram:dm:67890:12345"
    return runner


@pytest.mark.asyncio
async def test_status_no_active_task():
    runner = _make_runner()
    result = await runner._handle_task_command(_make_event("/task status"))
    assert "没有活跃任务" in result


@pytest.mark.asyncio
async def test_status_shows_latest_task():
    tct.create_task_state("Gateway task", objective="check status")
    runner = _make_runner()
    result = await runner._handle_task_command(_make_event("/task status"))
    assert "Gateway task" in result
    assert "任务控制塔" in result


@pytest.mark.asyncio
async def test_default_subcommand_is_status():
    tct.create_task_state("Default sub task")
    runner = _make_runner()
    result = await runner._handle_task_command(_make_event("/task"))
    assert "Default sub task" in result


@pytest.mark.asyncio
async def test_list_active_tasks():
    tct.create_task_state("First task")
    tct.create_task_state("Second task")
    runner = _make_runner()
    result = await runner._handle_task_command(_make_event("/task list"))
    assert "First task" in result
    assert "Second task" in result


@pytest.mark.asyncio
async def test_note_appends_to_latest_task():
    state = tct.create_task_state("Notable task")
    task_id = state["task_id"]

    runner = _make_runner()
    result = await runner._handle_task_command(
        _make_event("/task note investigated the failing test")
    )
    assert task_id in result

    reloaded = tct.load_task_state(task_id)
    messages = [e["message"] for e in reloaded["events"]]
    assert any("investigated the failing test" in m for m in messages)


@pytest.mark.asyncio
async def test_note_without_text_shows_usage():
    tct.create_task_state("any task")
    runner = _make_runner()
    result = await runner._handle_task_command(_make_event("/task note"))
    assert "用法" in result


@pytest.mark.asyncio
async def test_note_without_active_task():
    runner = _make_runner()
    result = await runner._handle_task_command(_make_event("/task note hello"))
    assert "没有活跃任务" in result


@pytest.mark.asyncio
async def test_resume_latest_and_by_id():
    state = tct.create_task_state("Resumable")
    task_id = state["task_id"]
    tct.update_task_state(task_id, next_step="do the next thing")
    runner = _make_runner()

    latest = await runner._handle_task_command(_make_event("/task resume"))
    assert "Resumable" in latest
    assert "核实" in latest  # reminds to verify git/file state

    by_id = await runner._handle_task_command(_make_event(f"/task resume {task_id}"))
    assert "Resumable" in by_id


@pytest.mark.asyncio
async def test_resume_unknown_id():
    runner = _make_runner()
    result = await runner._handle_task_command(_make_event("/task resume no-such-id"))
    assert "未找到" in result


@pytest.mark.asyncio
async def test_done_moves_to_completed():
    state = tct.create_task_state("Finishable")
    task_id = state["task_id"]
    runner = _make_runner()

    result = await runner._handle_task_command(_make_event("/task done"))
    assert task_id in result
    assert "完成" in result

    assert not tct._active_task_path(task_id).is_file()
    assert tct._completed_task_path(task_id).is_file()


@pytest.mark.asyncio
async def test_done_no_active_task():
    runner = _make_runner()
    result = await runner._handle_task_command(_make_event("/task done"))
    assert "没有活跃任务" in result


@pytest.mark.asyncio
async def test_unknown_subcommand_shows_usage():
    runner = _make_runner()
    result = await runner._handle_task_command(_make_event("/task frobnicate"))
    assert "用法" in result


@pytest.mark.asyncio
async def test_resume_updates_conversation_lane():
    state = tct.create_task_state("Lane selected task", objective="follow this lane")
    tct.create_task_state("Other newer task", objective="do not steal lane")
    runner = _make_runner()

    result = await runner._handle_task_command(
        _make_event(f"/task resume {state['task_id']}")
    )

    assert "Lane selected task" in result
    lane = tct.load_conversation_lane("telegram:dm:67890:12345")
    assert lane is not None
    assert lane["task_id"] == state["task_id"]
    assert lane["topic"] == "/task resume"
