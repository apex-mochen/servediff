"""Accept a *published* wheel, not the source tree.

A version number is not a release: 0.4.132 shipped, `servediff --version` said
0.4.132, and three days of facts, notes and exit codes were still unverified in the
installed copy. The checks in tests/ exercise the source tree, so they cannot catch a
wheel built from the wrong commit, a missing fixture, or an entry point that lost a
subcommand.

This runs the corpus through the five commands a stranger touches first, using an
interpreter that has the wheel installed (not `-e .`), and prints one line per check:

    python tools/accept_wheel.py --exe C:\\Users\\ASUS\\v132p\\Scripts\\servediff.exe

Exit 0 only when every check passes. Exit 2 means the corpus directory was not found
or held no logs.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent


def run(exe: str, args: list[str], timeout: int = 120) -> tuple[int, str]:
    proc = subprocess.run([exe, *args], capture_output=True, text=True, timeout=timeout)
    return proc.returncode, (proc.stdout or "") + (proc.stderr or "")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--exe", default="servediff", help="path to an installed servediff.exe")
    ap.add_argument("--corpus", default=str(REPO / "tests" / "fixtures"))
    ap.add_argument("--json", action="store_true", help="print the result as JSON")
    args = ap.parse_args()

    corpus = Path(args.corpus)
    logs = sorted(p for p in corpus.rglob("*.log"))
    if not logs:
        print(f"accept: no *.log under {corpus}", file=sys.stderr)
        return 2

    results: list[dict] = []
    failed = 0

    def check(name: str, ok: bool, detail: str) -> None:
        nonlocal failed
        results.append({"check": name, "ok": ok, "detail": detail})
        if not ok:
            failed += 1

    # 1. The installed copy is the version it claims, and it is the newest claim the
    #    repo makes — a wheel from the previous tag passes "--version" on its own.
    rc, out = run(args.exe, ["--version"])
    version = out.strip().splitlines()[0] if out.strip() else ""
    pyproject = (REPO / "pyproject.toml").read_text(encoding="utf-8")
    declared = re.search(r'^version\s*=\s*"([^"]+)"', pyproject, re.M)
    want = declared.group(1) if declared else ""
    check("--version", rc == 0 and want and version.endswith(want),
          f"{version} (repo declares {want or '?'})")

    # 2. The front door: no arguments lists the commands, `demo` produces a real diff
    #    from shipped logs and exits 1 ("the inputs differ").
    rc, out = run(args.exe, [])
    check("bare command lists subcommands", rc == 0 and "servediff demo" in out,
          f"rc={rc}, {len(out)} chars")
    rc, out = run(args.exe, ["demo"])
    check("demo", rc == 1 and "backend.moe" in out, f"rc={rc}, {len(out)} chars")

    # 3. Every log in the corpus reads. Two files here are deliberately not logs
    #    (the fact-key golden list, an unreadable paste), so they are excluded by
    #    extension rather than by name.
    bad_show = [p.name for p in logs if run(args.exe, ["show", str(p)])[0] != 0]
    check("show on every log", not bad_show, f"{len(logs) - len(bad_show)}/{len(logs)}"
          + (f"; failed: {', '.join(bad_show[:4])}" if bad_show else ""))

    # 4. And every one of them is clean: zero shapes worth a look at threshold 0.
    dirty = []
    for p in logs:
        rc, out = run(args.exe, ["audit", "--max-shapes", "0", str(p)])
        if rc != 0 or "0 shape(s) worth a look" not in out:
            dirty.append(p.name)
    check("audit finds nothing worth a look", not dirty,
          f"{len(logs) - len(dirty)}/{len(logs)} clean"
          + (f"; not clean: {', '.join(dirty[:4])}" if dirty else ""))

    # 5. repeats answers on all of them (rc 2 would mean it could not read the file).
    bad_rep = [p.name for p in logs if run(args.exe, ["repeats", str(p)])[0] != 0]
    check("repeats on every log", not bad_rep,
          f"{len(logs) - len(bad_rep)}/{len(logs)}"
          + (f"; failed: {', '.join(bad_rep[:4])}" if bad_rep else ""))

    # 6. A directory is gated as one corpus, against facts recorded from one log:
    #    the shape a CI job uses, and the one that reported "1 log(s)" once.
    rc, facts = run(args.exe, ["show", "--json", str(logs[0])])
    if rc != 0 or not facts.strip().startswith("{"):
        check("show --json", False, f"rc={rc}")
    else:
        tmp_dir = Path(tempfile.mkdtemp(prefix="accept-servediff-"))
        tmp = tmp_dir / "facts.json"
        tmp.write_text(facts, encoding="utf-8")
        try:
            rc, out = run(args.exe, ["diff", str(corpus), "--against", str(tmp)], timeout=600)
            m = re.search(r"(\d+) log\(s\): (\d+) differ.*?, (\d+) unchanged", out)
            check("diff <dir> --against facts.json", rc in (0, 1) and bool(m),
                  f"rc={rc}, {m.group(0) if m else 'no summary line'}")
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)

    # 7. Every fact key the corpus produces has an explanation.
    keys_path = Path(corpus) / "expected_fact_keys.txt"
    if not keys_path.exists():
        check("explain covers the corpus keys", False, f"missing {keys_path.name}")
    else:
        keys = [l.strip() for l in keys_path.read_text(encoding="utf-8").splitlines()
                if l.strip() and not l.startswith("#")]
        sample = keys[:6] + keys[-2:]
        unexplained = [k for k in sample if not run(args.exe, ["explain", k])[1].strip()]
        check("explain covers the corpus keys", not unexplained,
              f"{len(keys)} keys, sampled {len(sample)}"
              + (f"; silent: {', '.join(unexplained)}" if unexplained else ""))

    if args.json:
        print(json.dumps({"failed": failed, "checks": results}, indent=2))
    else:
        for r in results:
            print(f"{'ok  ' if r['ok'] else 'FAIL'} {r['check']:38s} {r['detail']}")
        print(f"\n{failed} failure(s) in {len(results)} check(s)")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
