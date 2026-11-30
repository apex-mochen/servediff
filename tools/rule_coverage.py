"""Which extraction rules does the fixture corpus actually exercise?

The rule table in `servediff.cli` is a list of (pattern, emit) pairs, and nothing in the
shipped code says whether a rule has ever fired. A rule whose pattern never matches any
line of any log in `tests/fixtures` is either dead weight or a rule written for a message
that has since been reworded — and it will keep answering "no fact" on real logs while
looking, from the outside, exactly like a rule that works.

This walks the corpus line by line through the same path `parse()` uses, counts matches per
rule position, and prints the positions with zero hits. `--json` gives the machine-readable
form used by the test.

    python tools/rule_coverage.py --repo .
    python tools/rule_coverage.py --repo . --json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from servediff.cli import LINE_RULES, _read_log, _normalize, _rules_for  # noqa: E402


def coverage(repo: Path) -> dict:
    """Count, per rule position, how many corpus lines matched it."""
    hits = [0] * len(LINE_RULES)
    files = sorted(p for p in (repo / "tests" / "fixtures").rglob("*") if p.is_file() and p.suffix in (".log",))
    files += sorted((repo / "tests" / "fixtures").rglob("*.log.gz"))
    lines = 0
    for path in files:
        try:
            text = _read_log(path)
        except Exception as exc:  # an unreadable fixture is a corpus problem, not a rule one
            print(f"note: {path}: skipped ({exc})", file=sys.stderr)
            continue
        for raw in text.splitlines():
            lines += 1
            line = _normalize(raw)
            for position, pattern, _emit, _literal in _rules_for(line):
                if pattern.search(line) is not None:
                    hits[position] += 1
    return {
        "files": len(files),
        "lines": lines,
        "rules": len(LINE_RULES),
        "hits": hits,
        "dead": [i for i, n in enumerate(hits) if n == 0],
    }


def report(data: dict, patterns: list[str]) -> str:
    out = []
    dead = set(data["dead"])
    out.append(f"{data['files']} log(s), {data['lines']} line(s), {data['rules']} rule(s)")
    for position, count in enumerate(data["hits"]):
        if position in dead:
            out.append(f"{position:>3}  {'  0':>7}  {patterns[position]}")
    out.append(
        f"{data['rules'] - len(data['dead'])} rule(s) fired, "
        f"{len(data['dead'])} never matched a line of this corpus"
    )
    return "\n".join(out)


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", default=".", help="checkout to read fixtures from")
    parser.add_argument("--json", action="store_true", help="print the coverage table as JSON")
    args = parser.parse_args(argv[1:])
    repo = Path(args.repo).resolve()
    data = coverage(repo)
    patterns = [pattern.pattern for pattern, _emit in LINE_RULES]
    if args.json:
        print(json.dumps({**data, "patterns": patterns}, indent=2, ensure_ascii=False))
    else:
        print(report(data, patterns))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
