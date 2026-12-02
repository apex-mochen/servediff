#!/usr/bin/env python3
"""Rehearse a release in a copy of the tree, without publishing anything.

Bumps the version and the action default in the copy, installs it into its own venv, runs the
suite and the corpus checks, builds the sdist and wheel, checks the sdist carries what the publish
workflow needs, then installs the sdist into a second venv and runs the tests that ship inside it.
The source tree is read-only throughout.

    python tools/rehearse_release.py --repo . --version 0.4.118 --notes release-body.md

`--notes` is a markdown file that contains a `## <version>` heading; that section becomes the new
CHANGELOG head. Without it the policy test fails, which the rehearsal reports like any other step.
"""

from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

SKIP_DIRS = {".git", "_site", "dist", "build", ".pytest_cache", "venv", ".venv", "sdvenv", "sdcheck"}

# files the publish workflow reads out of the tarball, and what it must not contain
SDIST_MUST = ["RELEASING.md", "CONTRIBUTING.md", "README.zh-CN.md", "CHANGELOG.md", "MANIFEST.in", "assets/demo.svg"]


def run(cmd, cwd=None, timeout=3600):
    proc = subprocess.run(
        [str(c) for c in cmd], cwd=str(cwd) if cwd else None, capture_output=True, text=True, timeout=timeout
    )
    return proc.returncode, (proc.stdout or "") + (proc.stderr or "")


def copy_tree(src: Path, dst: Path) -> None:
    shutil.copytree(
        src,
        dst,
        ignore=shutil.ignore_patterns(*[p for p in SKIP_DIRS if not p.startswith(".")] + ["*.egg-info", "*.pyc"]),
        ignore_dangling_symlinks=True,
    )
    shutil.rmtree(dst / ".git", ignore_errors=True)
    shutil.rmtree(dst / "_site", ignore_errors=True)


def section(notes: str, version: str) -> str:
    text = notes.replace("\r\n", "\n")
    body = text.split(f"\n## {version}\n", 1)[1]
    body = re.split(r"\n## ", body, maxsplit=1)[0]
    # a release body ends where the notes file starts talking about publishing
    body = re.split(r"\n---\n|\n# ", body, maxsplit=1)[0]
    return body.strip("\n")


def bump(tree: Path, version: str, notes: Path | None) -> list[str]:
    changes = []
    pp = tree / "pyproject.toml"
    old = re.search(r'^version = "([^"]+)"', pp.read_text(encoding="utf-8"), re.M).group(1)
    pp.write_text(
        re.sub(r'^version = "[^"]+"', f'version = "{version}"', pp.read_text(encoding="utf-8"), count=1, flags=re.M),
        encoding="utf-8",
    )
    changes.append(f"pyproject {old} -> {version}")

    action = tree / "action.yml"
    if action.exists():
        text = action.read_text(encoding="utf-8")
        text = re.sub(r'default: "\d+\.\d+\.\d+(?:\.dev\d+)?"', f'default: "{version}"', text, count=1)
        action.write_text(text, encoding="utf-8")
        changes.append(f"action.yml default -> {version}")

    if notes is not None:
        changelog = tree / "CHANGELOG.md"
        text = changelog.read_text(encoding="utf-8", newline="")
        marker = re.search(r"^## \d+\.\d+\.\d+", text, re.M).group(0)
        body = section(notes.read_text(encoding="utf-8"), version).replace("\n", "\r\n")
        head, rest = text.split(marker, 1)
        changelog.write_text(f"## {version}\r\n\r\n{body}\r\n\r\n{marker}{rest}", encoding="utf-8", newline="")
        changes.append(f"CHANGELOG head -> ## {version}")
    return changes


def venv_with(python: str, path: Path, packages: list[str], cwd: Path):
    run([python, "-m", "venv", path], cwd=cwd)
    py = path / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    code, text = run([py, "-m", "pip", "install", "-q", "--upgrade", "pip"], cwd=cwd)
    code, text = run([py, "-m", "pip", "install", "-q", *packages], cwd=cwd)
    return py, code, text


def failure_detail(text: str) -> str:
    """The line that says *why* a step failed, not the last line it printed.

    `invariants.py` prints one line per check and exits 1 if any failed, so a check that
    failed early is followed by `ok` lines: the last line of output names a passing check
    and the failing one is invisible in the report.
    """
    lines = [ln.strip() for ln in text.strip().splitlines()]
    for i, ln in enumerate(lines):
        if ln.startswith("FAIL"):
            nxt = lines[i + 1] if i + 1 < len(lines) else ""
            return f"{ln} — {nxt}" if nxt else ln
    return lines[-1] if lines else ""


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", default=".")
    parser.add_argument("--version", required=True)
    parser.add_argument("--notes", default=None, help="markdown file with a `## <version>` section")
    parser.add_argument("--out", default=None)
    parser.add_argument("--keep", action="store_true", help="keep the copy and the venvs")
    args = parser.parse_args()

    repo = Path(args.repo).resolve()
    out = Path(args.out or tempfile.mkdtemp(prefix="rehearse-")).resolve()
    tree = out / "tree"
    shutil.rmtree(tree, ignore_errors=True)
    copy_tree(repo, tree)
    notes = Path(args.notes) if args.notes else None

    results = []

    def step(name, ok, detail=""):
        results.append((name, ok, detail))
        print(f"{'ok  ' if ok else 'FAIL'} {name}{' — ' + detail if detail else ''}")

    for change in bump(tree, args.version, notes):
        print(f"bump {change}")

    build_py, code, text = venv_with(sys.executable, out / "venv", ["-e", ".[dev]", "build", "twine"], tree)
    step("venv + editable install", code == 0, text.strip().splitlines()[-1] if text.strip() else "")

    code, text = run([build_py, "-m", "pytest", "-q"], cwd=tree)
    passed = re.search(r"(\d+) passed", text)
    step("pytest", code == 0, passed.group(0) if passed else (text.strip().splitlines() or ["(no output)"])[-1])

    for name, script in (("corpus invariants", "tools/invariants.py"), ("rule coverage", "tools/rule_coverage.py")):
        code, text = run([build_py, script, "--repo", "."] if script.endswith("rule_coverage.py") else [build_py, script], cwd=tree)
        step(name, code == 0, failure_detail(text))

    code, text = run([build_py, "tools/check_wheel.py", "--repo", ".", "--out", out / "wheelcheck"], cwd=tree)
    step("check_wheel", code == 0, text.strip().splitlines()[-1] if text.strip() else "")

    dist = out / "dist"
    code, text = run([build_py, "-m", "build", "-o", dist], cwd=tree)
    step("build sdist+wheel", code == 0, text.strip().splitlines()[-1] if text.strip() else "")

    sdists = sorted(dist.glob("*.tar.gz")) if dist.exists() else []
    if not sdists:
        # a missing tarball is a finding, not a reason to stop reporting
        reason = "no .tar.gz in dist" if dist.exists() else "build produced no dist directory"
        for name in ("twine check", "sdist contents", "install sdist", "sdist version", "tests inside the sdist"):
            step(name, False, reason)
        failed = [r for r in results if not r[1]]
        print(f"\n{len(results) - len(failed)}/{len(results)} steps passed; copy at {tree}")
        if not args.keep:
            shutil.rmtree(out, ignore_errors=True)
        return 1

    code, text = run([build_py, "-m", "twine", "check", *sorted(dist.glob("*"))], cwd=tree)
    step("twine check", code == 0, f"{len(list(dist.glob('*')))} artefacts")

    sdist = sdists[0]
    base = f"servediff-{args.version}/"
    with tarfile.open(sdist) as t:
        names = t.getnames()
        missing = [n for n in SDIST_MUST if base + n not in names]
        counts = {
            "tools": sum(1 for n in names if n.startswith(base + "tools/") and n.endswith(".py")),
            "writeups": sum(1 for n in names if n.startswith(base + "writeups/") and n.endswith(".md")),
            "fixtures": sum(1 for n in names if n.startswith(base + "tests/fixtures/") and n.endswith(".log")),
            "samples": sum(1 for n in names if n.startswith(base + "samples/") and n.endswith(".log")),
        }
        has_action = base + "action.yml" in names
        head = t.extractfile(base + "CHANGELOG.md").read(200).decode("utf-8").splitlines()[:3]
    step(
        "sdist contents",
        not missing and not has_action and f"## {args.version}" in head,
        f"{sdist.stat().st_size} B, {counts}, head={head[-1]!r}, missing={missing}, action.yml={has_action}",
    )

    sd_py, code, text = venv_with(sys.executable, out / "sdvenv", ["pytest", "pyyaml", sdist], tree)
    step("install sdist", code == 0, "")
    code, text = run([sd_py, "-c", "import servediff; print(servediff.__version__)"], cwd=tree)
    step("sdist version", args.version in text, text.strip())

    unpack = out / "unpack"
    shutil.rmtree(unpack, ignore_errors=True)
    with tarfile.open(sdist) as t:
        try:
            t.extractall(unpack, filter="data")
        except TypeError:
            t.extractall(unpack)
    code, text = run([sd_py, "-m", "pytest", "-q"], cwd=unpack / f"servediff-{args.version}")
    step("tests inside the sdist", code == 0, text.strip().splitlines()[-1] if text.strip() else "")

    failed = [r for r in results if not r[1]]
    print(f"\n{len(results) - len(failed)}/{len(results)} steps passed; copy at {tree}")
    if not args.keep:
        shutil.rmtree(out, ignore_errors=True)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
