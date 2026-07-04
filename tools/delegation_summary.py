"""Utilities to keep delegated subagent results small in parent context.

Subagents can inspect large files and logs, but the parent conversation should
only receive a compact summary.  When a child returns an oversized summary, the
full text is stored under the active Hermes home and the in-context result is
replaced by a short preview plus a file path.
"""

from __future__ import annotations

import os
import tempfile
import time
import uuid
from pathlib import Path
from typing import Any

from hermes_constants import get_hermes_home

_MAX_INLINE_SUMMARY_CHARS = 2_000
_PREVIEW_CHARS = 1_200


def _atomic_write(path: Path, content: str) -> None:
    """Atomically write text content to ``path``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        Path(tmp_name).replace(path)
    except Exception:
        try:
            Path(tmp_name).unlink(missing_ok=True)
        finally:
            raise


def _result_path(
    *, task_index: int | None = None, delegation_id: str | None = None
) -> Path:
    """Return a stable destination path for a full delegation summary."""
    stamp = time.strftime("%Y%m%d-%H%M%S")
    suffix = uuid.uuid4().hex[:8]
    parts = [stamp]
    if delegation_id:
        parts.append(str(delegation_id))
    if task_index is not None:
        parts.append(f"task{task_index}")
    parts.append(suffix)
    return get_hermes_home() / "delegation-results" / ("-".join(parts) + ".md")


def compact_summary_text(
    summary: Any,
    *,
    task_index: int | None = None,
    delegation_id: str | None = None,
    max_inline_chars: int = _MAX_INLINE_SUMMARY_CHARS,
) -> tuple[Any, dict[str, Any]]:
    """Return ``(possibly_compacted_summary, metadata)`` for a child summary.

    Non-string and short summaries are returned unchanged. Long summaries are
    written to disk and replaced with a bounded preview that points to the full
    local file.
    """
    if not isinstance(summary, str):
        return summary, {}
    if len(summary) <= max_inline_chars:
        return summary, {}

    path = _result_path(task_index=task_index, delegation_id=delegation_id)
    header = [
        "# Full delegated subagent summary",
        "",
        f"- Created: {time.strftime('%Y-%m-%d %H:%M:%S %Z')}",
    ]
    if delegation_id:
        header.append(f"- Delegation ID: `{delegation_id}`")
    if task_index is not None:
        header.append(f"- Task index: `{task_index}`")
    header.extend(["", "---", "", summary, ""])
    _atomic_write(path, "\n".join(header))

    preview = summary[:_PREVIEW_CHARS].rstrip()
    compact = (
        f"{preview}\n\n"
        "[Full subagent summary omitted from parent context: "
        f"{len(summary):,} chars saved to {path}]"
    )
    return compact, {
        "summary_compacted": True,
        "summary_original_chars": len(summary),
        "summary_full_path": str(path),
    }


def compact_result_entry(
    entry: dict[str, Any], *, delegation_id: str | None = None
) -> dict[str, Any]:
    """Compact ``entry['summary']`` in-place and return ``entry``."""
    if not isinstance(entry, dict):
        return entry
    summary, meta = compact_summary_text(
        entry.get("summary"),
        task_index=entry.get("task_index")
        if isinstance(entry.get("task_index"), int)
        else None,
        delegation_id=delegation_id,
    )
    if meta:
        entry["summary"] = summary
        entry.update(meta)
    return entry


def compact_result_entries(
    entries: list[dict[str, Any]], *, delegation_id: str | None = None
) -> list[dict[str, Any]]:
    """Compact every result entry in a delegation results list."""
    for entry in entries:
        compact_result_entry(entry, delegation_id=delegation_id)
    return entries
