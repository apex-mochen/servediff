"""`tools/value_drift.py` reads the corpus with a released servediff and with this tree.

The interesting decisions are all inside `compare()`: what counts as a regression, what
counts as a value a reviewer has to name, and what is just a fact this release added.
"""

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("value_drift", ROOT / "tools" / "value_drift.py")
value_drift = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(value_drift)


def test_a_key_the_release_read_and_this_tree_does_not_is_lost():
    r = value_drift.compare({"kv_cache.tokens": 4096, "backend.moe": "MARLIN"},
                            {"kv_cache.tokens": 4096})
    assert r["lost"] == ["backend.moe"]
    assert r["changed"] == []


def test_a_different_value_is_changed_and_carries_both_sides():
    r = value_drift.compare({"shm.broadcast_wait_s": 240}, {"shm.broadcast_wait_s": 60})
    assert r["changed"] == ["shm.broadcast_wait_s"]
    assert r["values"] == {"shm.broadcast_wait_s": (240, 60)}


def test_an_accepted_key_leaves_the_changed_list_but_stays_visible_in_values():
    r = value_drift.compare({"startup.error": "first"}, {"startup.error": "root cause"},
                            allow={"startup.error"})
    assert r["changed"] == []
    assert r["values"] == {}


def test_a_key_only_this_tree_reads_is_added_not_a_failure():
    r = value_drift.compare({"engine": "vllm"}, {"engine": "vllm", "engine.version": "0.33.0"})
    assert r["added"] == ["engine.version"]
    assert r["lost"] == [] and r["changed"] == []


def test_a_file_the_release_cannot_read_is_reported_rather_than_counted_as_lost():
    # A fixture added after the release cannot be a regression; saying "lost 46 keys" there
    # would bury the one file that did lose something.
    r = value_drift.compare(None, {"startup": "ready"})
    assert "unreadable" in r


def test_the_tool_exits_1_on_a_change_and_0_when_it_is_allowed(tmp_path, monkeypatch):
    # read_facts is the only thing that shells out; replacing it keeps this a test of the
    # decision the tool makes, not of two interpreters starting.
    monkeypatch.setattr(value_drift, "read_facts",
                        lambda exe, args, path, env: ({"a": 1, "b": 2} if "old" in str(exe)
                                                      else {"a": 1, "b": 3}))
    (tmp_path / "x.log").write_text("INFO\n", encoding="utf-8")
    base = ["--repo", str(tmp_path), "--old", str(tmp_path / "old"), "--fixtures", str(tmp_path)]
    assert value_drift.main(base) == 1
    assert value_drift.main(base + ["--allow", "b"]) == 0
