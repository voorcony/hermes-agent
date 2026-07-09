"""Hermes Task Control Tower — four-tier task memory for long-running work.

The control tower gives Hermes a durable, file-backed memory of *what it is
working on* so a session can survive context compression — or a full crash and
restart — without losing the thread.  It deliberately mirrors the four-layer
project memory used elsewhere in the fleet:

* **L0 — Constitution** (``$HERMES_HOME/kb/l0-constitution.md``): the long-lived
  identity / operating charter.  Read-only here; we only surface a pointer and a
  short excerpt.
* **L1 — Project Card** (``$HERMES_HOME/kb/projects/<project_id>.yaml``): stable
  facts about a project (repo, goals, constraints) that outlive any single task.
* **L2 — Task State** (``$HERMES_HOME/tasks/active/<task_id>.yaml``): the live
  task — objective, acceptance criteria, next step, and an append-only event
  log.  Completed tasks move to ``tasks/completed/``.
* **L3 — Artifact Store** (``$HERMES_HOME/tasks/artifacts/<task_id>/``): bulky
  evidence (diffs, test logs, command output).  The task state keeps only a path
  and a short summary so the prompt never inlines a megabyte of pytest output.

Design rules honored throughout:

* Home directory is resolved via :func:`hermes_constants.get_hermes_home` — never
  hardcoded.
* Writes are atomic (temp file + ``os.replace``) so a crash mid-write can't
  corrupt a state file.
* Obvious secrets (``*_TOKEN``, ``*_SECRET``, ``PASSWORD``, ``API_KEY``,
  ``Bearer <...>``) are redacted before anything touches disk.
* Files are written human-readable (YAML when available, JSON otherwise) with
  conservative ``0o600`` permissions.

Everything returns plain ``dict`` structures for easy JSON/YAML round-tripping;
the dataclasses (:class:`ProjectCard`, :class:`TaskState`, :class:`TaskEvent`)
are internal scaffolding that document the shape.
"""

from __future__ import annotations

import json
import logging
import os
import re
import tempfile
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from hermes_constants import get_hermes_home

logger = logging.getLogger(__name__)

try:  # PyYAML is a normal dependency, but degrade gracefully if it's missing.
    import yaml  # type: ignore

    _HAVE_YAML = True
except Exception:  # pragma: no cover - exercised only on broken installs
    yaml = None  # type: ignore
    _HAVE_YAML = False


SCHEMA_VERSION = 1

# Default prompt budgets.  The control-tower block is injected into every fresh
# session's system prompt, so it must stay small (see render_task_control_prompt).
DEFAULT_PROMPT_MAX_CHARS = 4000
DEFAULT_PACK_MAX_CHARS = 8000

# How much of a large artifact we keep inline as a summary; the rest lives on
# disk under the artifact directory and is referenced by path only.
_ARTIFACT_SUMMARY_CHARS = 400
_EVENT_MESSAGE_CHARS = 600
_CONSTITUTION_EXCERPT_CHARS = 600
_MAX_EVENTS_PER_TASK = 200

# Delegation heuristics (see should_delegate_to_code_worker).
_DELEGATE_FILE_THRESHOLD = 3
_DELEGATE_TOKEN_THRESHOLD = 120_000
_CODE_KEYWORDS = (
    "pytest",
    "ruff",
    "mypy",
    "lint",
    "test suite",
    "unit test",
    "refactor",
    "compile",
    "build error",
    "traceback",
)

_SECRET_ASSIGNMENT_RE = re.compile(
    r"(?i)\b([A-Z0-9_]*(?:API[_-]?KEY|TOKEN|SECRET|PASSWORD|PASS|CREDENTIAL|PRIVATE[_-]?KEY)[A-Z0-9_]*)\s*[:=]\s*([^\s\n]+)"
)
_BEARER_RE = re.compile(r"(?i)\b(bearer\s+)[A-Za-z0-9._\-]{12,}")


# ─── Redaction & serialization helpers ────────────────────────────────────────


def _redact_text(value: Any) -> str:
    """Return *value* stringified with obvious credential material redacted.

    Matches ``NAME=secret`` / ``NAME: secret`` assignments where the name looks
    like a credential (``*TOKEN``, ``*SECRET``, ``PASSWORD``, ``API_KEY`` …) and
    ``Bearer <token>`` headers.  Best-effort — this is a safety net, not a
    guarantee, so callers should still avoid persisting raw secrets.
    """
    text = value if isinstance(value, str) else str(value)
    text = _SECRET_ASSIGNMENT_RE.sub(lambda m: f"{m.group(1)}=[REDACTED]", text)
    return _BEARER_RE.sub(lambda m: f"{m.group(1)}[REDACTED]", text)


def _redact_deep(value: Any) -> Any:
    """Recursively redact strings inside dicts/lists so metadata is safe too."""
    if isinstance(value, str):
        return _redact_text(value)
    if isinstance(value, dict):
        return {str(k): _redact_deep(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_redact_deep(item) for item in value]
    return value


def _now_iso(now: datetime | None = None) -> str:
    """Return an ISO-8601 UTC timestamp string (timezone-aware)."""
    moment = now or datetime.now(timezone.utc)
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=timezone.utc)
    return moment.astimezone(timezone.utc).isoformat()


def _serialize(data: Any) -> str:
    """Serialize *data* to a human-readable string (YAML preferred, JSON fallback).

    JSON output is intentionally valid YAML, so a file written in a
    PyYAML-less environment still round-trips through :func:`_deserialize` on a
    machine that does have PyYAML.
    """
    if _HAVE_YAML:
        return yaml.safe_dump(
            data, allow_unicode=True, sort_keys=False, default_flow_style=False
        )
    return json.dumps(data, ensure_ascii=False, indent=2) + "\n"


def _deserialize(text: str) -> Any:
    """Parse a control-tower file written by :func:`_serialize`."""
    if _HAVE_YAML:
        return yaml.safe_load(text)
    return json.loads(text)


def _atomic_write(path: Path, content: str, *, mode: int = 0o600) -> None:
    """Atomically write *content* to *path* with conservative permissions.

    Writes to a temp file in the destination directory, fsyncs, then
    ``os.replace``s into place so readers never observe a partial file.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.chmod(path.parent, 0o700)
    except OSError:
        pass
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_name, path)
        try:
            os.chmod(path, mode)
        except OSError:
            pass
    except Exception:
        try:
            Path(tmp_name).unlink(missing_ok=True)
        finally:
            raise


def _load_file(path: Path) -> dict | None:
    """Read and parse a control-tower file, returning ``None`` if absent/corrupt."""
    if not path.is_file():
        return None
    try:
        parsed = _deserialize(path.read_text(encoding="utf-8", errors="replace"))
    except Exception as exc:  # pragma: no cover - corruption is rare
        logger.warning("task control tower: failed to parse %s: %s", path, exc)
        return None
    return parsed if isinstance(parsed, dict) else None


# ─── Path roots ───────────────────────────────────────────────────────────────


def kb_root() -> Path:
    """Return the knowledge-base root (``$HERMES_HOME/kb``).

    Holds the L0 constitution and L1 project cards.
    """
    return get_hermes_home() / "kb"


def tasks_root() -> Path:
    """Return the task-store root (``$HERMES_HOME/tasks``).

    Holds ``active/``, ``completed/``, and ``artifacts/`` subdirectories.
    """
    return get_hermes_home() / "tasks"


def _projects_dir() -> Path:
    return kb_root() / "projects"


def _active_dir() -> Path:
    return tasks_root() / "active"


def _completed_dir() -> Path:
    return tasks_root() / "completed"


def _artifacts_dir() -> Path:
    return tasks_root() / "artifacts"


def _lanes_dir() -> Path:
    return tasks_root() / "lanes"


def _constitution_path() -> Path:
    return kb_root() / "l0-constitution.md"


def _active_task_path(task_id: str) -> Path:
    return _active_dir() / f"{task_id}.yaml"


def _completed_task_path(task_id: str) -> Path:
    return _completed_dir() / f"{task_id}.yaml"


# ─── Data structures ──────────────────────────────────────────────────────────


@dataclass
class TaskEvent:
    """A single append-only entry in a task's activity log."""

    seq: int
    type: str
    message: str
    timestamp: str
    artifact: str | None = None
    metadata: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        data: dict[str, Any] = {
            "seq": self.seq,
            "type": self.type,
            "message": self.message,
            "timestamp": self.timestamp,
        }
        if self.artifact:
            data["artifact"] = self.artifact
        if self.metadata:
            data["metadata"] = self.metadata
        return data


@dataclass
class ProjectCard:
    """L1 project card — stable facts that outlive any single task."""

    project_id: str
    name: str = ""
    description: str = ""
    repo: str = ""
    status: str = "active"
    goals: list = field(default_factory=list)
    constraints: list = field(default_factory=list)
    metadata: dict = field(default_factory=dict)
    created_at: str = ""
    updated_at: str = ""

    def to_dict(self) -> dict:
        return {
            "schema_version": SCHEMA_VERSION,
            "project_id": self.project_id,
            "name": self.name,
            "description": self.description,
            "repo": self.repo,
            "status": self.status,
            "goals": self.goals,
            "constraints": self.constraints,
            "metadata": self.metadata,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
        }


@dataclass
class TaskState:
    """L2 task state — the live unit of work Hermes is executing."""

    task_id: str
    title: str
    status: str = "active"
    project_id: str | None = None
    repo: str | None = None
    branch: str | None = None
    objective: str | None = None
    next_step: str | None = None
    summary: str | None = None
    acceptance: list = field(default_factory=list)
    events: list = field(default_factory=list)
    artifacts: list = field(default_factory=list)
    metadata: dict = field(default_factory=dict)
    created_at: str = ""
    updated_at: str = ""
    completed_at: str | None = None

    def to_dict(self) -> dict:
        return {
            "schema_version": SCHEMA_VERSION,
            "task_id": self.task_id,
            "title": self.title,
            "status": self.status,
            "project_id": self.project_id,
            "repo": self.repo,
            "branch": self.branch,
            "objective": self.objective,
            "next_step": self.next_step,
            "acceptance": self.acceptance,
            "summary": self.summary,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "completed_at": self.completed_at,
            "metadata": self.metadata,
            "artifacts": self.artifacts,
            "events": self.events,
        }


# ─── L0 Constitution ──────────────────────────────────────────────────────────


def load_constitution_excerpt(max_chars: int = _CONSTITUTION_EXCERPT_CHARS) -> str:
    """Return a short excerpt of the L0 constitution, or ``""`` if absent.

    We only surface a pointer plus the opening lines so the prompt stays small;
    the full charter lives on disk at ``$HERMES_HOME/kb/l0-constitution.md``.
    """
    path = _constitution_path()
    if not path.is_file():
        return ""
    try:
        text = path.read_text(encoding="utf-8", errors="replace").strip()
    except OSError:
        return ""
    text = _redact_text(text)
    if len(text) > max_chars:
        text = text[:max_chars].rstrip() + " …[truncated]"
    return text


# ─── L1 Project Card ──────────────────────────────────────────────────────────


def load_project_card(project_id: str) -> dict | None:
    """Load the L1 project card for *project_id*, or ``None`` if it does not exist."""
    if not project_id:
        return None
    return _load_file(_projects_dir() / f"{_safe_component(project_id)}.yaml")


def write_project_card(project_id: str, data: dict) -> Path:
    """Create or update the L1 project card for *project_id* and return its path.

    Existing ``created_at`` is preserved; ``updated_at`` is refreshed on every
    write.  All string content is redacted before it touches disk.
    """
    if not project_id:
        raise ValueError("project_id is required")
    project_id = _safe_component(project_id)
    path = _projects_dir() / f"{project_id}.yaml"

    existing = _load_file(path) or {}
    now = _now_iso()
    payload = _redact_deep(dict(data or {}))
    card = ProjectCard(
        project_id=project_id,
        name=str(payload.get("name", existing.get("name", "")) or ""),
        description=str(
            payload.get("description", existing.get("description", "")) or ""
        ),
        repo=str(payload.get("repo", existing.get("repo", "")) or ""),
        status=str(payload.get("status", existing.get("status", "active")) or "active"),
        goals=payload.get("goals", existing.get("goals", [])) or [],
        constraints=payload.get("constraints", existing.get("constraints", [])) or [],
        metadata=payload.get("metadata", existing.get("metadata", {})) or {},
        created_at=str(existing.get("created_at") or now),
        updated_at=now,
    )
    _atomic_write(path, _serialize(card.to_dict()))
    return path


# ─── Conversation Lane State ──────────────────────────────────────────────────


def _lane_path(gateway_session_key: str) -> Path:
    """Return the lane-state path for a gateway conversation key."""
    return _lanes_dir() / f"{_safe_component(gateway_session_key)}.yaml"


def update_conversation_lane(
    gateway_session_key: str,
    *,
    session_id: str | None = None,
    turn_id: str | None = None,
    topic: str | None = None,
    task_id: str | None = None,
    project_id: str | None = None,
    summary: str | None = None,
    metadata: dict | None = None,
) -> dict | None:
    """Record the latest discussion state for one gateway conversation lane.

    This is lane-scoped, not task-id scoped: a chat may discuss multiple tasks,
    and resume should follow the latest discussion lineage for that lane rather
    than blindly choosing the newest active task in the whole profile.
    """
    lane_key = str(gateway_session_key or "").strip()
    if not lane_key:
        return None
    path = _lane_path(lane_key)
    state = _load_file(path) or {
        "schema_version": SCHEMA_VERSION,
        "gateway_session_key": lane_key,
        "created_at": _now_iso(),
        "history": [],
    }
    now = _now_iso()
    if session_id:
        state["session_id"] = _redact_text(session_id)
    if turn_id:
        state["turn_id"] = _redact_text(turn_id)
    if topic:
        state["topic"] = _redact_text(topic)
    if task_id:
        state["task_id"] = _safe_component(task_id)
    if project_id:
        state["project_id"] = _safe_component(project_id)
    if summary:
        state["summary"] = _redact_text(summary)
    if metadata:
        merged = dict(state.get("metadata") or {})
        merged.update(_redact_deep(metadata))
        state["metadata"] = merged
    state["updated_at"] = now

    history = state.get("history") or []
    history.append({
        "timestamp": now,
        "session_id": _redact_text(session_id or state.get("session_id") or ""),
        "turn_id": _redact_text(turn_id or state.get("turn_id") or ""),
        "topic": _redact_text(topic or state.get("topic") or ""),
        "task_id": _safe_component(task_id or state.get("task_id") or ""),
        "summary": _redact_text(summary or state.get("summary") or ""),
    })
    state["history"] = history[-50:]
    _atomic_write(path, _serialize(state))
    return state


def load_conversation_lane(gateway_session_key: str) -> dict | None:
    """Load the latest discussion state for one gateway conversation lane."""
    if not gateway_session_key:
        return None
    return _load_file(_lane_path(gateway_session_key))


# ─── L2 Task State ────────────────────────────────────────────────────────────


def slugify_task_id(title: str, now: datetime | None = None) -> str:
    """Return a sortable, filesystem-safe task id derived from *title*.

    Format: ``YYYYMMDD-HHMMSS-<slug>`` (UTC).  The timestamp prefix keeps ids
    chronologically sortable and near-unique; the slug is a lowercased,
    hyphenated, length-capped rendering of the title.  Passing an explicit
    *now* makes the result deterministic for tests.
    """
    moment = now or datetime.now(timezone.utc)
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=timezone.utc)
    stamp = moment.astimezone(timezone.utc).strftime("%Y%m%d-%H%M%S")

    slug = re.sub(r"[^a-z0-9]+", "-", (title or "").lower()).strip("-")
    if len(slug) > 50:
        slug = slug[:50].rstrip("-")
    if not slug:
        slug = "task"
    return f"{stamp}-{slug}"


def _safe_component(value: str) -> str:
    """Return *value* reduced to a safe single path component (no traversal)."""
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "-", str(value or "")).strip("-. ")
    cleaned = cleaned.replace("..", "-")
    return cleaned or "unnamed"


def create_task_state(
    title: str,
    project_id: str | None = None,
    repo: str | None = None,
    branch: str | None = None,
    objective: str | None = None,
    acceptance: list | None = None,
    metadata: dict | None = None,
) -> dict:
    """Create a new active L2 task and persist it under ``tasks/active/``.

    Returns the task-state dict (including its generated ``task_id``).  An
    initial ``created`` event is recorded so the activity log is never empty.
    """
    now = _now_iso()
    task_id = slugify_task_id(title)
    # Guard against an id collision within the same second by suffixing.
    if _active_task_path(task_id).exists() or _completed_task_path(task_id).exists():
        suffix = 2
        while (
            _active_task_path(f"{task_id}-{suffix}").exists()
            or _completed_task_path(f"{task_id}-{suffix}").exists()
        ):
            suffix += 1
        task_id = f"{task_id}-{suffix}"

    state = TaskState(
        task_id=task_id,
        title=_redact_text(title or "untitled"),
        status="active",
        project_id=_safe_component(project_id) if project_id else None,
        repo=_redact_text(repo) if repo else None,
        branch=_redact_text(branch) if branch else None,
        objective=_redact_text(objective) if objective else None,
        acceptance=[_redact_text(a) for a in (acceptance or [])],
        metadata=_redact_deep(dict(metadata or {})),
        created_at=now,
        updated_at=now,
    )
    initial_event = TaskEvent(
        seq=1,
        type="created",
        message=f"Task created: {state.title}",
        timestamp=now,
    )
    state.events = [initial_event.to_dict()]
    _atomic_write(_active_task_path(task_id), _serialize(state.to_dict()))
    return state.to_dict()


def load_task_state(task_id: str) -> dict | None:
    """Load a task state by id, checking ``active/`` then ``completed/``.

    Returns ``None`` if no such task exists in either location.
    """
    if not task_id:
        return None
    task_id = _safe_component(task_id)
    return _load_file(_active_task_path(task_id)) or _load_file(
        _completed_task_path(task_id)
    )


def _iter_active_states() -> list[dict]:
    """Return every active task state, parsed."""
    active = _active_dir()
    if not active.is_dir():
        return []
    states: list[dict] = []
    for path in active.glob("*.yaml"):
        data = _load_file(path)
        if data:
            states.append(data)
    return states


def list_active_tasks() -> list[dict]:
    """Return all active task states sorted newest first.

    Public wrapper for gateway/CLI surfaces; callers should not rely on the
    private ``_iter_active_states`` helper.
    """
    states = _iter_active_states()
    states.sort(
        key=lambda s: (
            str(s.get("updated_at") or ""),
            str(s.get("created_at") or ""),
            str(s.get("task_id") or ""),
        ),
        reverse=True,
    )
    return states


def _trim_events(state: dict) -> None:
    """Keep the event log bounded so long-lived tasks do not grow forever."""
    events = state.get("events")
    if isinstance(events, list) and len(events) > _MAX_EVENTS_PER_TASK:
        state["events"] = events[-_MAX_EVENTS_PER_TASK:]


def load_latest_active_task() -> dict | None:
    """Return the most recently updated active task, or ``None`` if none exist.

    "Most recent" is decided by ``updated_at`` with ``task_id`` as a stable
    tiebreaker (task ids carry a timestamp prefix, so this is chronological).
    """
    states = _iter_active_states()
    if not states:
        return None
    states.sort(
        key=lambda s: (
            str(s.get("updated_at") or ""),
            str(s.get("created_at") or ""),
            str(s.get("task_id") or ""),
        )
    )
    return states[-1]


def update_task_state(task_id: str, **fields: Any) -> dict:
    """Merge *fields* into an active task's state and persist it.

    ``metadata`` merges shallowly; other keys overwrite.  ``updated_at`` is
    refreshed automatically.  Raises ``KeyError`` if the active task is missing.
    """
    task_id = _safe_component(task_id)
    path = _active_task_path(task_id)
    state = _load_file(path)
    if state is None:
        raise KeyError(f"active task not found: {task_id}")

    for key, value in fields.items():
        if key in {"task_id", "created_at", "events"}:
            # Identity, creation time, and the append-only log are protected.
            continue
        if key == "metadata" and isinstance(value, dict):
            merged = dict(state.get("metadata") or {})
            merged.update(_redact_deep(value))
            state["metadata"] = merged
        elif key == "acceptance" and isinstance(value, list):
            state["acceptance"] = [_redact_text(a) for a in value]
        else:
            state[key] = _redact_deep(value)

    state["updated_at"] = _now_iso()
    _trim_events(state)
    _atomic_write(path, _serialize(state))
    return state


def append_task_event(
    task_id: str,
    event_type: str,
    message: str,
    artifact: str | None = None,
    metadata: dict | None = None,
) -> dict:
    """Append an event to an active task's log and persist it.

    The message and metadata are redacted.  Returns the updated task-state
    dict.  Raises ``KeyError`` if the active task is missing.
    """
    task_id = _safe_component(task_id)
    path = _active_task_path(task_id)
    state = _load_file(path)
    if state is None:
        raise KeyError(f"active task not found: {task_id}")

    events = state.get("events") or []
    next_seq = (max((int(e.get("seq", 0)) for e in events), default=0)) + 1
    text = _redact_text(message or "")
    if len(text) > _EVENT_MESSAGE_CHARS:
        text = text[:_EVENT_MESSAGE_CHARS].rstrip() + " …[truncated]"
    event = TaskEvent(
        seq=next_seq,
        type=str(event_type or "note"),
        message=text,
        timestamp=_now_iso(),
        artifact=artifact,
        metadata=_redact_deep(dict(metadata or {})),
    )
    events.append(event.to_dict())
    state["events"] = events
    state["updated_at"] = event.timestamp
    _trim_events(state)
    _atomic_write(path, _serialize(state))
    return state


def write_artifact(task_id: str, name: str, content: str) -> Path:
    """Write L3 artifact *content* to ``tasks/artifacts/<task_id>/<name>``.

    Large logs/diffs/test output belong here — the task state records only the
    path and a short redacted summary so the prompt never inlines them.  Returns
    the artifact path.  Records an ``artifact`` event and appends to the task's
    ``artifacts`` index when the task is active.
    """
    task_id = _safe_component(task_id)
    safe_name = _safe_component(name) if name else "artifact.txt"
    artifact_dir = _artifacts_dir() / task_id
    artifact_path = artifact_dir / safe_name

    text = content if isinstance(content, str) else str(content)
    redacted = _redact_text(text)
    _atomic_write(artifact_path, redacted)

    summary = redacted.strip().replace("\n", " ")
    if len(summary) > _ARTIFACT_SUMMARY_CHARS:
        summary = summary[:_ARTIFACT_SUMMARY_CHARS].rstrip() + " …[truncated]"

    # Record the artifact against the active task, if there is one.
    path = _active_task_path(task_id)
    state = _load_file(path)
    if state is not None:
        artifacts = state.get("artifacts") or []
        artifacts.append({
            "name": safe_name,
            "path": str(artifact_path),
            "bytes": len(redacted.encode("utf-8")),
            "summary": summary,
            "created_at": _now_iso(),
        })
        state["artifacts"] = artifacts
        state["updated_at"] = _now_iso()
        _trim_events(state)
        _atomic_write(path, _serialize(state))
        try:
            append_task_event(
                task_id,
                "artifact",
                f"Wrote artifact {safe_name}: {summary}",
                artifact=str(artifact_path),
            )
        except KeyError:
            pass
    return artifact_path


def complete_task(task_id: str, summary: str | None = None) -> dict:
    """Mark an active task complete and move it to ``tasks/completed/``.

    Records a ``completed`` event, stamps ``completed_at``/``summary``, then
    atomically relocates the state file.  Returns the final state dict.  Raises
    ``KeyError`` if the active task is missing.
    """
    task_id = _safe_component(task_id)
    active_path = _active_task_path(task_id)
    state = _load_file(active_path)
    if state is None:
        raise KeyError(f"active task not found: {task_id}")

    now = _now_iso()
    if summary:
        state["summary"] = _redact_text(summary)
    state["status"] = "completed"
    state["completed_at"] = now
    state["updated_at"] = now

    events = state.get("events") or []
    next_seq = (max((int(e.get("seq", 0)) for e in events), default=0)) + 1
    events.append(
        TaskEvent(
            seq=next_seq,
            type="completed",
            message=_redact_text(summary) if summary else "Task completed.",
            timestamp=now,
        ).to_dict()
    )
    state["events"] = events

    completed_path = _completed_task_path(task_id)
    _atomic_write(completed_path, _serialize(state))
    try:
        active_path.unlink(missing_ok=True)
    except OSError as exc:  # pragma: no cover - best effort
        logger.warning("task control tower: failed to remove active file: %s", exc)
    return state


# ─── Compression / handoff integration ────────────────────────────────────────


def checkpoint_active_task(
    reason: str,
    *,
    approx_tokens: int | None = None,
    session_id: str | None = None,
    gateway_session_key: str | None = None,
) -> dict | None:
    """Append a lightweight checkpoint event to the latest active task, if any.

    Called from the compression/handoff path so a task's log records *when* and
    *why* context was compressed — never the message contents.  Best-effort:
    returns the updated state, or ``None`` when there is no active task or the
    write fails (it must never block compression).
    """
    try:
        latest = load_latest_active_task()
        if not latest:
            return None
        task_id = str(latest.get("task_id") or "")
        if not task_id:
            return None
        metadata: dict[str, Any] = {}
        if approx_tokens is not None:
            metadata["approx_tokens"] = int(approx_tokens)
        if session_id:
            metadata["session_id"] = str(session_id)
        if gateway_session_key:
            metadata["gateway_session_key"] = str(gateway_session_key)
        updated = append_task_event(
            task_id,
            "checkpoint",
            f"Context checkpoint ({reason}).",
            metadata=metadata,
        )
        if gateway_session_key:
            update_conversation_lane(
                gateway_session_key,
                session_id=session_id,
                task_id=task_id,
                project_id=str(updated.get("project_id") or "") or None,
                topic=f"Context checkpoint ({reason})",
                summary=str(updated.get("objective") or updated.get("title") or ""),
            )
        return updated
    except Exception as exc:  # pragma: no cover - defensive
        logger.debug("task control tower checkpoint skipped: %s", exc)
        return None


# ─── Claude Code delegation policy ────────────────────────────────────────────


def should_delegate_to_code_worker(
    task_state: dict | None,
    changed_files: list | None = None,
    approx_tokens: int | None = None,
) -> tuple[bool, list[str]]:
    """Decide whether a task should be handed to a dedicated code worker.

    Returns ``(should_delegate, reasons)``.  Delegation is advised when any of:

    * ``metadata.code_task`` is truthy (caller flagged it as a coding task);
    * many files changed (``>= _DELEGATE_FILE_THRESHOLD``);
    * the context is large (``approx_tokens >= _DELEGATE_TOKEN_THRESHOLD``);
    * the title/objective/acceptance mention a code loop (pytest, ruff, lint,
      refactor, traceback, …).

    ``reasons`` is a human-friendly (Chinese) list explaining the decision so it
    can be surfaced to the user.
    """
    reasons: list[str] = []
    state = task_state or {}
    metadata = state.get("metadata") or {}

    if isinstance(metadata, dict) and metadata.get("code_task"):
        reasons.append("任务已标记为代码任务（metadata.code_task）")

    files = changed_files or []
    if len(files) >= _DELEGATE_FILE_THRESHOLD:
        reasons.append(
            f"改动文件较多（{len(files)} 个，阈值 {_DELEGATE_FILE_THRESHOLD}）"
        )

    if approx_tokens is not None and approx_tokens >= _DELEGATE_TOKEN_THRESHOLD:
        reasons.append(
            f"上下文体量大（约 {approx_tokens} tokens，阈值 {_DELEGATE_TOKEN_THRESHOLD}）"
        )

    haystack_parts = [
        str(state.get("title") or ""),
        str(state.get("objective") or ""),
        " ".join(str(a) for a in (state.get("acceptance") or [])),
    ]
    haystack = " ".join(haystack_parts).lower()
    hit = [kw for kw in _CODE_KEYWORDS if kw in haystack]
    if hit:
        reasons.append("目标/验收涉及代码循环：" + ", ".join(hit))

    return (bool(reasons), reasons)


def render_code_worker_pack(
    task_id: str, max_chars: int = DEFAULT_PACK_MAX_CHARS
) -> str:
    """Render a compact briefing pack for a delegated code worker.

    The pack summarizes L0/L1/L2 plus acceptance criteria and artifact *paths*
    (never inline logs), so a fresh Claude Code worker can pick up the task
    without the parent's full context.  Returns ``""`` if the task is unknown.
    """
    state = load_task_state(task_id)
    if not state:
        return ""

    lines: list[str] = ["# Code Worker Pack — 代码执行分流包", ""]
    lines.append(
        "你是代码执行者。以下是任务控制塔的精简上下文；先核实 git / 文件状态再动手，"
        "大日志只看引用路径，不要假设它们仍然有效。"
    )
    lines.append("")

    excerpt = load_constitution_excerpt(max_chars=300)
    if excerpt:
        lines.append("## L0 宪法（摘要）")
        lines.append(excerpt)
        lines.append("")

    project_id = state.get("project_id")
    if project_id:
        card = load_project_card(str(project_id))
        if card:
            lines.append(f"## L1 项目卡片：{card.get('name') or project_id}")
            if card.get("repo"):
                lines.append(f"- Repo: `{card.get('repo')}`")
            if card.get("description"):
                lines.append(f"- 描述: {card.get('description')}")
            for goal in (card.get("goals") or [])[:5]:
                lines.append(f"- 目标: {goal}")
            lines.append("")

    lines.append(f"## L2 任务：{state.get('title')}")
    lines.append(f"- Task ID: `{state.get('task_id')}`")
    lines.append(f"- 状态: {state.get('status')}")
    if state.get("repo"):
        lines.append(f"- Repo: `{state.get('repo')}`")
    if state.get("branch"):
        lines.append(f"- 分支: `{state.get('branch')}`")
    if state.get("objective"):
        lines.append(f"- 目标: {state.get('objective')}")
    if state.get("next_step"):
        lines.append(f"- 下一步: {state.get('next_step')}")

    acceptance = state.get("acceptance") or []
    if acceptance:
        lines.append("")
        lines.append("### 验收标准")
        for item in acceptance:
            lines.append(f"- [ ] {item}")

    artifacts = state.get("artifacts") or []
    if artifacts:
        lines.append("")
        lines.append("### 证据 / Artifact 路径（不内联，按需读取）")
        for art in artifacts[-8:]:
            lines.append(f"- `{art.get('path')}` — {art.get('summary')}")

    content = "\n".join(lines)
    if len(content) > max_chars:
        content = content[:max_chars].rstrip() + "\n…[pack truncated]"
    return content


# ─── Prompt rendering ─────────────────────────────────────────────────────────


def render_task_control_prompt(
    max_chars: int = DEFAULT_PROMPT_MAX_CHARS,
    *,
    gateway_session_key: str | None = None,
) -> str:
    """Render the Task Control Tower block for the system prompt.

    When a gateway lane is provided, the lane's most recent discussed task wins
    over the profile-wide latest task. This follows conversation lineage rather
    than locking onto a fixed task id or guessing from global mtimes. Returns
    ``""`` when there is no lane state and no active task.
    """
    lane = load_conversation_lane(gateway_session_key or "")
    latest = None
    if lane and lane.get("task_id"):
        latest = load_task_state(str(lane.get("task_id")))
    if latest is None:
        latest = load_latest_active_task()
    if not latest and not lane:
        return ""

    active_states = _iter_active_states()
    lines: list[str] = ["# Hermes 任务控制塔 (Task Control Tower)", ""]
    lines.append(
        "以下是从文件态恢复的任务状态。**用户当前消息始终优先**；这只是恢复上下文，"
        "不是任务定义。继续任何任务前，先真实核实 git / 文件 / PR / CI 状态，不要只相信本摘要。"
    )
    lines.append("")

    if lane:
        lines.append("## 当前讨论航道")
        lines.append(f"- Lane: `{lane.get('gateway_session_key')}`")
        if lane.get("session_id"):
            lines.append(f"- 最近 Session: `{lane.get('session_id')}`")
        if lane.get("turn_id"):
            lines.append(f"- 最近 Turn: `{lane.get('turn_id')}`")
        if lane.get("topic"):
            lines.append(f"- 最近话题: {lane.get('topic')}")
        if lane.get("summary"):
            lines.append(f"- 摘要: {lane.get('summary')}")
        lines.append("")

    if latest is None:
        content = "\n".join(lines)
        if len(content) > max_chars:
            content = content[:max_chars].rstrip() + "\n…[task control tower truncated]"
        return content

    if _constitution_path().is_file():
        lines.append(
            "- L0 宪法: `$HERMES_HOME/kb/l0-constitution.md`（存在，需要时读取）"
        )

    project_id = latest.get("project_id")
    if project_id:
        card = load_project_card(str(project_id))
        if card:
            lines.append(
                f"- L1 项目: {card.get('name') or project_id}"
                + (f" · repo `{card.get('repo')}`" if card.get("repo") else "")
            )
        else:
            lines.append(f"- L1 项目: `{project_id}`")

    lines.append("")
    lines.append(f"## 当前任务 (L2): {latest.get('title')}")
    lines.append(f"- Task ID: `{latest.get('task_id')}`")
    if latest.get("branch"):
        lines.append(f"- 分支: `{latest.get('branch')}`")
    if latest.get("objective"):
        lines.append(f"- 目标: {latest.get('objective')}")
    if latest.get("next_step"):
        lines.append(f"- 下一步: {latest.get('next_step')}")

    acceptance = latest.get("acceptance") or []
    if acceptance:
        lines.append("- 验收: " + "；".join(str(a) for a in acceptance[:4]))

    events = latest.get("events") or []
    if events:
        lines.append("")
        lines.append("最近事件：")
        for event in events[-3:]:
            lines.append(f"  - [{event.get('type')}] {event.get('message')}")

    artifacts = latest.get("artifacts") or []
    if artifacts:
        lines.append(
            f"- 证据目录: `{_artifacts_dir() / str(latest.get('task_id'))}`"
            f"（{len(artifacts)} 个 artifact，按需读取）"
        )

    if len(active_states) > 1:
        lines.append("")
        lines.append(
            f"另有 {len(active_states) - 1} 个活跃任务；用 `/task list` 查看，"
            "`/task resume <id>` 切换。"
        )

    content = "\n".join(lines)
    if len(content) > max_chars:
        content = content[:max_chars].rstrip() + "\n…[task control tower truncated]"
    return content


__all__ = [
    "SCHEMA_VERSION",
    "ProjectCard",
    "TaskState",
    "TaskEvent",
    "kb_root",
    "tasks_root",
    "slugify_task_id",
    "load_constitution_excerpt",
    "load_project_card",
    "write_project_card",
    "create_task_state",
    "load_task_state",
    "load_latest_active_task",
    "list_active_tasks",
    "update_conversation_lane",
    "load_conversation_lane",
    "update_task_state",
    "append_task_event",
    "write_artifact",
    "complete_task",
    "checkpoint_active_task",
    "should_delegate_to_code_worker",
    "render_code_worker_pack",
    "render_task_control_prompt",
]
