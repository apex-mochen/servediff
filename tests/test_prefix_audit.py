"""`tools/prefix_audit.py` puts a tag in front of every line and counts what it costs.

The counts are the whole argument — a reader that keeps every fact under a tag and one that
loses a third of them look identical in a test suite, because the suite reads fixtures as
they sit on disk.
"""

import importlib.util
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("prefix_audit", ROOT / "tools" / "prefix_audit.py")
prefix_audit = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(prefix_audit)


def _env():
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT / "src")
    return env


def test_a_fixture_keeps_its_keys_under_a_tag_without_a_pid():
    fixture = (ROOT / "tests" / "fixtures" / "vllm-issue-2026-12"
               / "71119-tag-without-pid-shm-wait.log")
    plain = prefix_audit.read_keys(sys.executable, str(fixture), _env())
    assert "shm.broadcast_wait_s" in plain
    assert "kv_cache.memory_gib" in plain


def test_audit_counts_a_lossless_corpus_as_zero(tmp_path):
    source = (ROOT / "tests" / "fixtures" / "vllm-issue-2026-12"
              / "71119-tag-without-pid-shm-wait.log")
    (tmp_path / "one.log").write_text(source.read_text(encoding="utf-8"), encoding="utf-8")
    r = prefix_audit.audit(sys.executable, _env(), [str(tmp_path / "one.log")], "(APIServer) ")
    assert r == {"files": 1, "files_losing_facts": 0, "files_parsed_empty": 0,
                 "keys_lost": 0, "unreadable": 0}


def test_an_interpreter_that_cannot_read_is_counted_as_unreadable(tmp_path):
    (tmp_path / "one.log").write_text("INFO whatever\n", encoding="utf-8")
    r = prefix_audit.audit("no-such-python-here", {}, [str(tmp_path / "one.log")], "(APIServer) ")
    assert r["unreadable"] == 1
    assert r["keys_lost"] == 0


def test_the_tool_fails_a_run_when_the_tree_loses_a_key(tmp_path, monkeypatch):
    def fake_audit(interpreter, env, logs, tag):
        return {"files": len(logs), "files_losing_facts": 1, "files_parsed_empty": 0,
                "keys_lost": 2, "unreadable": 0}
    monkeypatch.setattr(prefix_audit, "audit", fake_audit)
    (tmp_path / "logs").mkdir()
    (tmp_path / "logs" / "a.log").write_text("x\n", encoding="utf-8")
    assert prefix_audit.main(["--repo", str(tmp_path), "--fixtures", str(tmp_path / "logs")]) == 1
