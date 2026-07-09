"""The Task Control Tower block is injected into the system prompt's context
tier only when an active task exists.

Uses the same agent-mock + patch scaffolding as ``test_system_prompt.py`` so the
heavy prompt builders (soul, environment, context files) are stubbed out and we
isolate the control-tower injection. ``HERMES_HOME`` is a per-test tempdir
(global conftest fixture), so ``render_task_control_prompt`` reads real files.
"""

from types import SimpleNamespace
from unittest.mock import patch

from agent import task_control_tower as tct
from agent.system_prompt import build_system_prompt_parts


def _make_agent(**overrides):
    base = dict(
        load_soul_identity=False,
        skip_context_files=False,
        valid_tool_names=[],
        _task_completion_guidance=False,
        _tool_use_enforcement=False,
        _environment_probe=False,
        _kanban_worker_guidance="",
        _memory_store=None,
        _memory_manager=None,
        model="",
        provider="",
        platform="",
        pass_session_id=False,
        session_id="",
    )
    base.update(overrides)
    return SimpleNamespace(**base)


def _context(agent):
    with (
        patch("run_agent.load_soul_md", return_value=""),
        patch("run_agent.build_nous_subscription_prompt", return_value=""),
        patch("run_agent.build_environment_hints", return_value=""),
        patch("run_agent.build_context_files_prompt", return_value=""),
    ):
        parts = build_system_prompt_parts(agent)
    return parts["context"]


def test_no_injection_without_active_task():
    context = _context(_make_agent())
    assert "任务控制塔" not in context


def test_injects_summary_with_active_task():
    tct.create_task_state(
        "Injected task",
        objective="verify injection",
    )
    context = _context(_make_agent())
    assert "任务控制塔" in context
    assert "Injected task" in context
    # The framing that the user's current message takes priority is present.
    assert "用户当前消息" in context


def test_injection_disappears_after_completion():
    state = tct.create_task_state("temporary task")
    assert "任务控制塔" in _context(_make_agent())

    tct.complete_task(state["task_id"])
    assert "任务控制塔" not in _context(_make_agent())


def test_lane_discussed_task_wins_over_global_latest_task():
    first = tct.create_task_state(
        "绘画任务",
        objective="继续上一轮绘画讨论",
    )
    tct.update_task_state(first["task_id"], next_step="验收画布状态")
    later = tct.create_task_state(
        "后台代码任务",
        objective="全局最新但不是当前 QQ 航道",
    )
    tct.update_task_state(later["task_id"], next_step="不要自动抢占绘画航道")
    tct.update_conversation_lane(
        "qqbot:dm:voorcony",
        session_id="sess-drawing",
        turn_id="turn-9",
        topic="上一轮在讨论绘画任务",
        task_id=first["task_id"],
        summary="继续绘画航道，不要被其它后台任务抢占",
    )

    context = _context(_make_agent(_gateway_session_key="qqbot:dm:voorcony"))

    assert "当前讨论航道" in context
    assert "sess-drawing" in context
    assert "上一轮在讨论绘画任务" in context
    assert "绘画任务" in context
    assert "## 当前任务 (L2): 后台代码任务" not in context


def test_lane_without_task_still_restores_topic_context():
    tct.update_conversation_lane(
        "qqbot:dm:voorcony",
        session_id="sess-topic",
        turn_id="turn-3",
        topic="只是在讨论架构方向",
        summary="没有绑定固定 task_id，但需要记住讨论航道",
    )

    context = _context(_make_agent(_gateway_session_key="qqbot:dm:voorcony"))

    assert "任务控制塔" in context
    assert "当前讨论航道" in context
    assert "只是在讨论架构方向" in context
    assert "没有绑定固定 task_id" in context
