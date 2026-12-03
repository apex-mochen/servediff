"""The numbers our documents quote must still be the numbers the tool prints.

`tools/check_doc_counts.py` re-runs every `servediff diff <a> <b>` a document pastes a
`N difference(s); M fact(s) identical` block for, and fails when the quoted count is no
longer what comes out. This test runs it against the corpus we ship, so a rule that adds
a row breaks the build instead of silently making the front page wrong (that is how
53 became 54 while four files kept saying 53).

Pairs whose logs we do not ship are skipped by the tool; the floor below keeps the test
from passing just because everything was skipped.
"""

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOCS = [ROOT / "README.md", ROOT / "README.zh-CN.md"] + sorted((ROOT / "writeups").glob("*.md"))

# Fixture-backed claims: the two comparisons of the README pair are not among them (those
# logs live outside the repo), so this floor counts only what tests/fixtures can prove.
AT_LEAST_AGREED = 5


def test_quoted_counts_match_the_tool():
    argv = [sys.executable, str(ROOT / "tools" / "check_doc_counts.py"), *map(str, DOCS),
            "--logs", str(ROOT / "tests" / "fixtures"), "--exe", sys.executable,
            "--repo", str(ROOT)]
    out = subprocess.run(argv, capture_output=True, text=True)
    assert out.returncode == 0, out.stdout + out.stderr
    tail = out.stdout.strip().splitlines()[-1]
    assert "0 disagreed" in tail, tail
    agreed = int(tail.split(" agreed")[0].split()[-1])
    assert agreed >= AT_LEAST_AGREED, "only %d claim(s) could be checked:\n%s" % (agreed, out.stdout)


def test_quoted_corpus_counts_are_checked_too():
    """`N log(s), M line(s), K rule(s)` drifts whenever a fixture or a rule lands."""
    argv = [sys.executable, str(ROOT / "tools" / "check_doc_counts.py"),
            str(ROOT / "writeups" / "rules-that-never-fire.md"),
            "--logs", str(ROOT / "tests" / "fixtures"), "--exe", sys.executable,
            "--repo", str(ROOT)]
    out = subprocess.run(argv, capture_output=True, text=True)
    assert out.returncode == 0, out.stdout + out.stderr
    corpus = [ln for ln in out.stdout.splitlines() if " corpus " in ln]
    assert corpus, out.stdout
    assert corpus[0].startswith("ok"), corpus[0]
