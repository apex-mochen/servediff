"""`tools/accept_wheel.py` is the only check that runs against an installed wheel.

The rest of the suite imports from `src/`, so a wheel built from the wrong commit or a
missing entry point passes every test here and still ships broken. That makes this tool
part of the release path, which means it needs its own guard: it must fail loudly on an
empty corpus instead of printing "0 failure(s) in N check(s)" over nothing, which is the
same trap `diff <dir>` had at 0.4.111.
"""

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TOOL = ROOT / "tools" / "accept_wheel.py"


def test_the_acceptance_tool_refuses_an_empty_corpus(tmp_path):
    proc = subprocess.run([sys.executable, str(TOOL), "--corpus", str(tmp_path)],
                          capture_output=True, text=True, timeout=60)
    assert proc.returncode == 2, proc.stdout + proc.stderr
    assert "no *.log" in (proc.stdout + proc.stderr)


def test_the_acceptance_tool_names_the_corpus_key_list_it_expects():
    text = TOOL.read_text(encoding="utf-8")
    assert "expected_fact_keys.txt" in text, "the explain check must read the real key list"
    assert "0 shape(s) worth a look" in text, "the audit check must read the CLI's own verdict"
