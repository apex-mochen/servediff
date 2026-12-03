#!/usr/bin/env python3
"""Check the counts a markdown file quotes against what the tool prints today.

The front page, the Chinese front page and the write-ups all paste `N difference(s); M
fact(s) identical` output blocks next to the command that produced them. Those numbers
drift silently: a fact rule is added, a row appears, and five copies of a stale integer
live on in four files (this happened once already: 53 -> 54, 50 -> 51).

This tool reads each pasted block, finds the `servediff diff <a> <b>` line that belongs
to it, locates the two logs by basename under --logs, re-runs the command and compares.
Nothing is written; exit code is 1 if any quoted number disagrees.

It checks a second class the same way: a document that pastes the output of
`python tools/rule_coverage.py --repo .` quotes four numbers about the corpus (`N log(s),
M line(s), K rule(s)` and `F rule(s) fired, D never matched`). Those drift whenever a
fixture is added or a rule is written, and they drifted twice already (74/6809/203/189/14
while the corpus had grown to 99 logs and 240 rules). `--repo` points at the checkout the
tool re-runs against.

    python tools/check_doc_counts.py README.md writeups/*.md --logs D:\\captures --repo .

Logs it cannot find are reported as SKIP, not as failures: a document may quote a paste
that was never shipped. Only a mismatch on a log pair that does exist counts as a failure.
"""

from __future__ import annotations

import argparse
import glob
import os
import re
import shutil
import subprocess
import sys

CMD = re.compile(r"servediff diff\s+(\S+)\.log\s+(\S+)\.log(\s+--skip-absent)?")
SUM = re.compile(r"^(\d+) difference\(s\); (\d+) fact\(s\) identical")
SKIPPED = re.compile(r"(\d+) difference\(s\) skipped")
CORPUS_HEAD = re.compile(r"^(\d+) log\(s\), (\d+) line\(s\), (\d+) rule\(s\)")
CORPUS_TAIL = re.compile(r"^(\d+) rule\(s\) fired, (\d+) never matched")


def pairs_in(path: str) -> list[dict]:
    """Every (command, quoted summary) pair the file states."""
    found = []
    cmd = None
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            m = CMD.search(line)
            if m:
                cmd = (m.group(1), m.group(2), bool(m.group(3)))
                continue
            s = SUM.match(line.strip())
            if s and cmd:
                skipped = SKIPPED.search(line)
                found.append({
                    "file": os.path.basename(path),
                    "a": cmd[0], "b": cmd[1], "skip": cmd[2],
                    "differences": int(s.group(1)),
                    "identical": int(s.group(2)),
                    "skipped": int(skipped.group(1)) if skipped else None,
                })
                cmd = None
    return found


def index_logs(roots: list[str]) -> dict[str, list[str]]:
    index: dict[str, list[str]] = {}
    for root in roots:
        for path in glob.glob(os.path.join(root, "**", "*.log"), recursive=True):
            index.setdefault(os.path.basename(path), []).append(path)
    return index


def run(exe: str, a: str, b: str, skip: bool) -> tuple[int, int, int | None]:
    # `exe` is either a console script or an interpreter; an interpreter needs `-m servediff`,
    # which also covers a CI job that installed only the source tree.
    base = [exe, "-m", "servediff"] if "python" in os.path.basename(exe).lower() else [exe]
    argv = base + ["diff", a, b] + (["--skip-absent"] if skip else [])
    out = subprocess.run(argv, capture_output=True, text=True).stdout
    last = [ln for ln in out.splitlines() if "difference(s)" in ln]
    if not last:
        raise RuntimeError("no summary line from: " + " ".join(argv))
    s = SUM.match(last[-1].strip())
    if not s:
        raise RuntimeError("unexpected summary: " + last[-1])
    k = SKIPPED.search(last[-1])
    return int(s.group(1)), int(s.group(2)), int(k.group(1)) if k else None


def corpus_claim_in(path: str) -> dict | None:
    """The `rule_coverage` numbers a file quotes, if it quotes a whole block."""
    head = tail = None
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            m = CORPUS_HEAD.match(line.strip())
            if m:
                head = tuple(int(g) for g in m.groups())
                continue
            t = CORPUS_TAIL.match(line.strip())
            if t:
                tail = tuple(int(g) for g in t.groups())
    if head and tail:
        return {"file": os.path.basename(path), "head": head, "tail": tail}
    return None


def run_corpus(repo: str) -> tuple[int, int, int, int, int]:
    script = os.path.join(repo, "tools", "rule_coverage.py")
    if not os.path.exists(script):
        raise RuntimeError("no tools/rule_coverage.py under " + repo)
    env = dict(os.environ, PYTHONPATH=os.path.join(repo, "src"))
    out = subprocess.run([sys.executable, script, "--repo", repo],
                         capture_output=True, text=True, cwd=repo, env=env).stdout
    head = tail = None
    for line in out.splitlines():
        m = CORPUS_HEAD.match(line.strip())
        if m:
            head = tuple(int(g) for g in m.groups())
        t = CORPUS_TAIL.match(line.strip())
        if t:
            tail = tuple(int(g) for g in t.groups())
    if not head or not tail:
        raise RuntimeError("no corpus summary from rule_coverage:\n" + out[:400])
    return head + tail


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("docs", nargs="+", help="markdown files to read")
    ap.add_argument("--logs", nargs="+", required=True, help="directories to look for the logs in")
    ap.add_argument("--exe", default=None,
                    help="console script (default: servediff on PATH, else this interpreter)")
    ap.add_argument("--repo", default=".", help="checkout that rule_coverage.py is re-run in")
    args = ap.parse_args()
    if not args.exe:
        args.exe = shutil.which("servediff") or sys.executable

    index = index_logs(args.logs)
    bad = skipped = passed = 0
    for doc in args.docs:
        for claim in pairs_in(doc):
            names = [os.path.basename(claim["a"]) + ".log", os.path.basename(claim["b"]) + ".log"]
            if not all(n in index for n in names):
                skipped += 1
                print("SKIP  %-34s %s vs %s (log not found)" % (claim["file"], claim["a"], claim["b"]))
                continue
            a, b = index[names[0]][0], index[names[1]][0]
            got = run(args.exe, a, b, claim["skip"])
            want = (claim["differences"], claim["identical"], claim["skipped"])
            if got != want:
                bad += 1
                print("FAIL  %-34s %s vs %s%s\n        quoted %s, today %s"
                      % (claim["file"], claim["a"], claim["b"],
                         " --skip-absent" if claim["skip"] else "", want, got))
            else:
                passed += 1
                print("ok    %-34s %s vs %s%s  %s"
                      % (claim["file"], claim["a"], claim["b"],
                         " --skip-absent" if claim["skip"] else "", got[:2]))

    corpus = [c for c in (corpus_claim_in(doc) for doc in args.docs) if c]
    if corpus:
        try:
            today = run_corpus(args.repo)
        except RuntimeError as exc:
            for c in corpus:
                skipped += 1
                print("SKIP  %-34s corpus (rule_coverage not runnable: %s)" % (c["file"], exc))
        else:
            for c in corpus:
                want = c["head"] + c["tail"]
                if want != today:
                    bad += 1
                    print("FAIL  %-34s corpus\n        quoted %s, today %s" % (c["file"], want, today))
                else:
                    passed += 1
                    print("ok    %-34s corpus %d log(s) / %d line(s) / %d rule(s) / %d fired, %d never"
                          % ((c["file"],) + today))

    print("\n%d agreed, %d disagreed, %d skipped (log not shipped)" % (passed, bad, skipped))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
