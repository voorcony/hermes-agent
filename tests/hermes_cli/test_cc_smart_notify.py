"""Tests for the Claude Code direct notification wrapper."""

from pathlib import Path
from types import SimpleNamespace

import importlib.machinery
import importlib.util


def _load_module():
    path = Path(__file__).resolve().parents[2] / "scripts" / "cc-smart-notify"
    loader = importlib.machinery.SourceFileLoader("cc_smart_notify", str(path))
    spec = importlib.util.spec_from_loader("cc_smart_notify", loader)
    module = importlib.util.module_from_spec(spec)
    assert spec is not None and spec.loader is not None
    spec.loader.exec_module(module)
    return module


mod = _load_module()


def test_build_message_omits_missing_done_file(tmp_path):
    """A configured done-file path should only be shown if it exists."""
    log_path = tmp_path / "cc.log"
    log_path.write_text("ok", encoding="utf-8")
    missing = tmp_path / "missing_done.txt"

    msg = mod.build_message(
        name="demo",
        code=0,
        elapsed=1.2,
        log_path=log_path,
        done_file=missing,
        requests=[],
        include_tail=False,
    )

    assert "Claude Code 任务完成" in msg
    assert str(log_path) in msg
    assert str(missing) not in msg
    assert "不进入主会话上下文" in msg


def test_extract_requests_from_log_and_done_file(tmp_path):
    """ACTION_REQUEST/HERMES_REQUEST lines become operator requests."""
    log_path = tmp_path / "cc.log"
    done_path = tmp_path / "done.txt"
    log_path.write_text("ACTION_REQUEST: 请杀掉进程 abc\n", encoding="utf-8")
    done_path.write_text("HERMES_REQUEST: 继续补测试\n", encoding="utf-8")

    requests = mod.extract_requests([done_path, log_path])

    assert requests == ["继续补测试", "请杀掉进程 abc"]


def test_send_message_unsets_cron_auto_delivery(monkeypatch):
    """Direct send clears cron duplicate-delivery env vars before invoking Hermes."""
    captured = {}
    monkeypatch.setenv("HERMES_CRON_AUTO_DELIVER_CHAT_ID", "same-chat")
    monkeypatch.setenv("HERMES_CRON_AUTO_DELIVER_PLATFORM", "qqbot")
    monkeypatch.setenv("HERMES_CRON_SESSION", "1")

    def fake_run(cmd, **kwargs):
        captured["cmd"] = cmd
        captured["env"] = kwargs["env"]
        return SimpleNamespace(returncode=0, stdout="sent")

    monkeypatch.setattr(mod.subprocess, "run", fake_run)

    assert mod.send_message("qqbot:123", "hello", "hermes") == 0
    assert captured["cmd"] == ["hermes", "send", "--to", "qqbot:123", "hello"]
    assert "HERMES_CRON_AUTO_DELIVER_CHAT_ID" not in captured["env"]
    assert "HERMES_CRON_AUTO_DELIVER_PLATFORM" not in captured["env"]
    assert "HERMES_CRON_SESSION" not in captured["env"]


def test_redacts_secret_tail(tmp_path):
    """Notification tails should not leak obvious secret assignments."""
    log_path = tmp_path / "cc.log"
    log_path.write_text("API_KEY=sk-very-secret\nnormal\n", encoding="utf-8")

    out = mod.tail(log_path)

    assert "sk-very-secret" not in out
    assert "[REDACTED]" in out
