"""Read every fixture with a released servediff and with this tree, and name the drift.

A release is supposed to add facts, not lose them. Nothing in the test suite can see that:
the tests read this tree only, so a rule that quietly stops matching a fixture it used to
read still passes. This compares the two readers on the same corpus and separates the three
outcomes that matter:

- **lost** — the released version read a key and this tree does not. That is a regression.
- **changed** — both read it, with a different value. Sometimes intended (a fix that now
  reads the right number); it still has to be named before a release.
- **added** — this tree reads a key the release did not. That is what a release is for.

Usage:

    python -m venv %TEMP%\\sd117 && %TEMP%\\sd117\\Scripts\\pip install servediff==0.4.117
    python tools/value_drift.py --old %TEMP%\\sd117\\Scripts\\servediff.exe

Exit 1 when anything was lost or changed (`--allow` names the ones a reviewer has accepted),
0 otherwise. Every fixture is read twice; on this corpus that is about ninety seconds.
"""
import argparse
import glob
import json
import os
import subprocess
import sys


def read_facts(exe, args, path, env):
    pd = subprocess.run([exe, *args, "show", path, "--json"], capture_output=True,
                        text=True, encoding="utf-8", errors="replace", env=env)
    try:
        doc = json.loads(pd.stdout)
    except ValueError:
        return None
    table = doc.get("facts") if isinstance(doc, dict) and isinstance(doc.get("facts"), dict) else doc
    if not isinstance(table, dict):
        return None
    return {k: (v.get("value") if isinstance(v, dict) else v) for k, v in table.items()}


def compare(old, new, allow=()):
    """Split the drift into lost / changed / added, with the values on both sides."""
    if old is None or new is None:
        return {"unreadable": [(None, old is not None, new is not None)]}
    lost = sorted(set(old) - set(new))
    added = sorted(set(new) - set(old))
    changed = sorted(k for k in set(old) & set(new) if old[k] != new[k] and k not in allow)
    return {"lost": lost, "changed": changed, "added": added,
            "values": {k: (old[k], new[k]) for k in changed}}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default=os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    ap.add_argument("--old", required=True, help="the released servediff executable")
    ap.add_argument("--fixtures", default=None)
    ap.add_argument("--allow", default="", help="comma-separated keys a reviewer accepted")
    a = ap.parse_args(argv)

    repo = os.path.abspath(a.repo)
    exe_new = sys.executable
    env_new = dict(os.environ)
    env_new["PYTHONPATH"] = os.path.join(repo, "src")
    env_old = dict(os.environ)
    env_old.pop("PYTHONPATH", None)  # else the release imports this tree and compares itself
    allow = {k.strip() for k in a.allow.split(",") if k.strip()}

    fixtures = a.fixtures or os.path.join(repo, "tests", "fixtures")
    logs = sorted(glob.glob(os.path.join(fixtures, "**", "*.log"), recursive=True))

    lost = changed = unreadable = added = 0
    for f in logs:
        short = os.path.relpath(f, repo)
        r = compare(read_facts(a.old, [], f, env_old),
                    read_facts(exe_new, ["-m", "servediff"], f, env_new), allow)
        if "unreadable" in r:
            unreadable += 1
            print("UNREADABLE  %s  old=%r new=%r" % (short, *r["unreadable"][0][1:]))
        for key in r.get("lost", ()):
            lost += 1
            print("LOST        %s  %s" % (short, key))
        for key in r.get("changed", ()):
            changed += 1
            old_value, new_value = r["values"][key]
            print("CHANGED     %s  %s\n    was: %r\n    now: %r"
                  % (short, key, _brief(old_value), _brief(new_value)))
        added += len(r.get("added", ()))

    print("%d fixture(s): %d lost, %d changed, %d added, %d unreadable"
          % (len(logs), lost, changed, added, unreadable))
    if lost or changed:
        print("a lost key is a regression; a changed value has to be named as intended"
              " (--allow key1,key2) before the release")
        return 1
    return 0


def _brief(value, limit=120):
    text = repr(value)
    return text if len(text) <= limit else text[:limit] + "…"


if __name__ == "__main__":
    sys.exit(main())
