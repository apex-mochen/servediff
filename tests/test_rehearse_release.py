"""A rehearsal that cannot build still reports every step instead of crashing.

tools/rehearse_release.py used to call ``next(dist.glob("*.tar.gz"))`` unguarded. A build that
produced no tarball raised ``StopIteration``: the five steps that need the tarball were never
reported and the run ended with a traceback rather than a summary. This test fakes the build
failure and asserts the report is complete.
"""

import importlib.util
import sys
from pathlib import Path

TOOL = Path(__file__).resolve().parents[1] / "tools" / "rehearse_release.py"


def load_tool():
    spec = importlib.util.spec_from_file_location("rehearse_release", TOOL)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_a_build_without_a_tarball_still_reports_every_step(tmp_path, capsys, monkeypatch):
    tool = load_tool()
    # everything below the copy/bump is driven through run(); keep the filesystem out of it
    monkeypatch.setattr(tool, "copy_tree", lambda src, dst: dst.mkdir(parents=True, exist_ok=True))
    monkeypatch.setattr(tool, "bump", lambda tree, version, notes: [])

    def fake_run(cmd, cwd=None, timeout=3600):
        text = " ".join(str(c) for c in cmd)
        if "-m build" in text:
            return 1, "error: Backend subprocess exited without returning a result"
        if "-m twine" in text:
            raise AssertionError("twine must not run when there is no artefact to check")
        return 0, "ok"

    monkeypatch.setattr(tool, "run", fake_run)
    monkeypatch.setattr(sys, "argv", ["rehearse", "--version", "9.9.9", "--out", str(tmp_path / "out")])

    assert tool.main() == 1

    out = capsys.readouterr().out
    assert "FAIL build sdist+wheel" in out
    assert "FAIL twine check" in out
    assert "FAIL sdist contents" in out
    assert "FAIL install sdist" in out
    assert "FAIL sdist version" in out
    assert "FAIL tests inside the sdist" in out
    # the run ends with a count, not a traceback: only the build and what depends on it failed
    assert "5/11 steps passed" in out


def test_a_failed_check_is_named_even_when_later_checks_pass():
    """`invariants.py` prints one line per check and exits 1 if any failed. Reporting the last
    line then names a passing check — `ok diff on gz agrees with plain` — and the one that
    failed is invisible, which is how a 10/11 rehearsal reads like a mystery."""
    tool = load_tool()
    text = (
        "72 log(s) under /tmp/tree/tests/fixtures\n"
        "ok    self-diff is empty             72 log(s)\n"
        "FAIL  text/json/markdown agree       1 log(s)\n"
        "        tests/fixtures/vllm-2026-10/a.log\n"
        "ok    diff on gz agrees with plain   72 pair(s)\n"
    )
    assert tool.failure_detail(text) == (
        "FAIL  text/json/markdown agree       1 log(s)"
        " — tests/fixtures/vllm-2026-10/a.log")
    assert tool.failure_detail("") == ""
    assert tool.failure_detail("all fine\nsecond") == "second"
