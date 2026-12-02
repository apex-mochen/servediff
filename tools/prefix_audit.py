"""Put a process tag in front of every line of every fixture and count what it costs.

A tag is what a real paste arrives with — `--prefix`, `docker compose logs`, or vLLM's own
per-process logger — and it sits exactly where the anchored rules expect a column. The test
suite cannot see this: it reads fixtures as they are on disk, so a reader that drops facts
under a tag still passes. This measures it instead, once per corpus, with the tag you name.

    python tools/prefix_audit.py --tag "(APIServer) "                  # vLLM 0.34's shape
    python tools/prefix_audit.py --tag "(APIServer pid=263) "          # the pid shape
    python tools/prefix_audit.py --tag "(APIServer) " --old %TEMP%\\sd118\\Scripts\\python.exe

Reports three numbers per reader: files that lose at least one key, files that parse to
nothing, and keys lost in total. Exit 1 when this tree loses anything under the tag, so a
regression in prefix handling fails a run instead of being read in a writeup.

Both readers are measured in-process, through `servediff.parse`, so the counts are the same
kind of count; going through `show --json` would count a file that parses to nothing as
"unreadable" instead of "lost every key", which is the more interesting number.

The measurement that made 0.4.118's claim and 0.4.119's: with `(APIServer) `, 0.4.118 lost
facts from 36 of 75 fixtures, parsed 18 to nothing and dropped 746 keys; 0.4.119 lost none.
"""
import argparse
import glob
import json
import os
import subprocess
import sys
import tempfile

_KEYS = ("import sys, json, servediff\n"
         "text = open(sys.argv[1], encoding='utf-8', errors='replace').read()\n"
         "print(json.dumps(sorted(servediff.parse(text)['facts'])))\n")


def read_keys(interpreter, path, env):
    try:
        pd = subprocess.run([interpreter, "-c", _KEYS, path], capture_output=True,
                            text=True, encoding="utf-8", errors="replace", env=env)
    except OSError:
        return None  # an interpreter that is not there reads nothing, which is a measurement
    try:
        return set(json.loads(pd.stdout))
    except ValueError:
        return None


def audit(interpreter, env, logs, tag):
    """Read every log plain and prefixed; return the three counts."""
    lost_files = empty = lost_keys = unreadable = 0
    with tempfile.TemporaryDirectory() as td:
        for path in logs:
            plain = read_keys(interpreter, path, env)
            if plain is None:
                unreadable += 1
                continue
            with open(path, encoding="utf-8", errors="replace") as fh:
                text = fh.read()
            tagged = os.path.join(td, "tagged.log")
            with open(tagged, "w", encoding="utf-8", newline="\n") as fh:
                fh.write("".join(tag + line + "\n" for line in text.splitlines()))
            after = read_keys(interpreter, tagged, env)
            if after is None:
                unreadable += 1
                continue
            missing = plain - after
            if missing:
                lost_files += 1
                lost_keys += len(missing)
            if plain and not after:
                empty += 1
    return {"files": len(logs), "files_losing_facts": lost_files,
            "files_parsed_empty": empty, "keys_lost": lost_keys, "unreadable": unreadable}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default=os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    ap.add_argument("--tag", default="(APIServer) ", help="what every line is prefixed with")
    ap.add_argument("--old", default=None,
                    help="the python.exe of an environment with a released servediff")
    ap.add_argument("--fixtures", default=None)
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)

    repo = os.path.abspath(a.repo)
    fixtures = a.fixtures or os.path.join(repo, "tests", "fixtures")
    logs = sorted(glob.glob(os.path.join(fixtures, "**", "*.log"), recursive=True))
    env_new = dict(os.environ)
    env_new["PYTHONPATH"] = os.path.join(repo, "src")

    results = {"tag": a.tag, "tree": audit(sys.executable, env_new, logs, a.tag)}
    if a.old:
        env_old = dict(os.environ)
        env_old.pop("PYTHONPATH", None)  # else the release imports this tree and measures itself
        results["old"] = audit(a.old, env_old, logs, a.tag)

    if a.json:
        print(json.dumps(results, indent=2))
    else:
        for name in ("old", "tree"):
            if name in results:
                r = results[name]
                print("%-4s %s -> %d file(s): %d lose facts, %d parse empty, %d keys lost,"
                      " %d unreadable" % (name, a.tag, r["files"], r["files_losing_facts"],
                                          r["files_parsed_empty"], r["keys_lost"], r["unreadable"]))
    tree = results["tree"]
    return 1 if (tree["files_losing_facts"] or tree["keys_lost"] or tree["unreadable"]) else 0


if __name__ == "__main__":
    sys.exit(main())
