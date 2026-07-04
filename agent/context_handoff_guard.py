"""Stop-turn guard for near-full context windows.

When a session reaches the last few percent of its model context, continuing the
same turn risks losing the task to provider context errors or a lossy
compression cycle.  This module writes the durable handoff snapshot and returns
a user-facing stop message so the user can start a fresh session that injects
that handoff.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

from agent.context_handoff import write_context_handoff

logger = logging.getLogger(__name__)

_DEFAULT_STOP_RATIO = 0.70


@dataclass(frozen=True)
class ContextStopDecision:
    """Result returned when the current turn should stop for handoff."""

    prompt_tokens: int
    context_length: int
    stop_ratio: float
    message: str


def _coerce_ratio(value: Any, default: float = _DEFAULT_STOP_RATIO) -> float:
    """Return a sane ratio in ``(0, 1]`` for the handoff stop threshold."""
    try:
        ratio = float(value)
    except (TypeError, ValueError):
        return default
    if ratio <= 0 or ratio > 1:
        return default
    return ratio


def context_handoff_stop_ratio(agent: Any) -> float:
    """Return the context usage ratio at which Hermes should stop and hand off."""
    raw = getattr(agent, "context_handoff_stop_ratio", None)
    return _coerce_ratio(raw)


def should_stop_for_context_handoff(agent: Any, prompt_tokens: int | None) -> bool:
    """Return True when a real prompt token count is in the final context band."""
    try:
        tokens = int(prompt_tokens or 0)
    except (TypeError, ValueError):
        return False
    if tokens <= 0:
        return False
    compressor = getattr(agent, "context_compressor", None)
    try:
        context_length = int(getattr(compressor, "context_length", 0) or 0)
    except (TypeError, ValueError):
        context_length = 0
    if context_length <= 0:
        return False
    # Once the guard fires in a turn, do not repeatedly append stop messages.
    if getattr(agent, "_context_handoff_stop_triggered", False):
        return False
    return tokens >= int(context_length * context_handoff_stop_ratio(agent))


def _stop_message(prompt_tokens: int, context_length: int, stop_ratio: float) -> str:
    """Build the concise user-facing handoff stop message."""
    used_pct = (prompt_tokens / context_length) * 100 if context_length else 0.0
    remaining_pct = max(0.0, 100.0 - used_pct)
    return (
        "⚠️ 上下文只剩最后约 "
        f"{remaining_pct:.1f}%（已用 {prompt_tokens:,}/{context_length:,} tokens）。\n"
        "我已把当前任务、最近消息和 TODO 写入本地 handoff。为避免上下文爆掉导致任务丢失，"
        "本轮先安全停止。\n\n"
        "请直接开新会话说：`继续上一个会话的任务`。新会话会自动读取 handoff，"
        "并先核实真实 git/文件/部署状态再继续。"
    )


def maybe_stop_for_context_handoff(
    agent: Any,
    messages: list[dict[str, Any]],
    *,
    prompt_tokens: int | None,
    focus_topic: str | None = None,
) -> ContextStopDecision | None:
    """Write a durable handoff and return a stop decision if the window is full.

    The guard intentionally uses provider-reported ``prompt_tokens`` whenever
    possible. Rough estimates are too noisy for a hard stop and should keep
    flowing through normal compression instead.
    """
    if not should_stop_for_context_handoff(agent, prompt_tokens):
        return None
    compressor = getattr(agent, "context_compressor", None)
    context_length = int(getattr(compressor, "context_length", 0) or 0)
    tokens = int(prompt_tokens or 0)
    ratio = context_handoff_stop_ratio(agent)
    write_context_handoff(
        agent,
        messages,
        reason="context_stop_5_percent_remaining",
        approx_tokens=tokens,
        focus_topic=focus_topic or "context handoff stop",
    )
    setattr(agent, "_context_handoff_stop_triggered", True)
    logger.warning(
        "context handoff stop triggered: prompt_tokens=%s context_length=%s ratio=%.3f",
        tokens,
        context_length,
        ratio,
    )
    return ContextStopDecision(
        prompt_tokens=tokens,
        context_length=context_length,
        stop_ratio=ratio,
        message=_stop_message(tokens, context_length, ratio),
    )
