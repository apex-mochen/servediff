# When this package gets a release

Thirty days produced 126 versions here, 37 of them on 2026-11-23. That number is on PyPI
forever, and it is the first thing a stranger reads about the project — before the README,
before a single log. A tool that argues "these startup logs differ in ways nobody sees" cannot
itself look like a firehose.

So a release needs a reason a user can feel, not a commit.

## Ship when

1. **A capability lands that an existing user can invoke** — a new command, flag, section of
   output, or a number that was previously missing. `0.4.113` is the model: `repeats` used to
   say `something was moving` and now names the line.
2. **A defect that would make a conclusion wrong is fixed** — a fact parsed from the wrong
   line, an exit code that lies, a corpus counted twice. Correctness ships immediately; that
   is the one case where the seven-day rule below does not apply.

## Do not ship

- A README, CHANGELOG or docs-only edit. The PyPI long description is frozen at build time, so
  it will lag by one release; that lag is cheaper than another version number. `uses:` in a
  README shows up on PyPI when the next real capability ships.
- One commit. Batch: at least **seven days** between feature releases, and two or more
  user-visible changes in them when possible.
- A version bump to "test the pipeline". Use `python -m build` and a local install for that.

## Checklist, in order

1. `pytest -q` green locally; the `sdist` CI job green (it runs the suite from the unpacked sdist).
2. Read the corpus with the release that is still on PyPI and with this tree, and look at what
   moved: `python tools/value_drift.py --old <venv-of-the-last-release>/Scripts/servediff.exe`.
   It exits 1 on two things — a key the release read and this tree does not (`LOST`, a
   regression) and a key whose value changed (`CHANGED`, which has to be named as intended with
   `--allow key`). `added` rows are the release's reason to exist and need no decision. The
   test suite cannot see a rule that stopped matching a fixture it used to read; this is the
   check that can.
3. `CHANGELOG.md` gets a `## <version>` section written as before/after, quoting real output —
   not "improved repeats". The section is the release body, verbatim.
4. `pyproject.toml` version bumped; `action.yml` `version` default bumped to it. A test
   (`test_the_action_runs_the_gate_at_the_published_version`) fails if the two drift, so the
   action never installs a release the repository is not.
5. Tag `v<version>`, create the release from the CHANGELOG section, no `target_commitish`.
   Publishing runs on the release event.
6. Wait for PyPI, then install **from PyPI** into a clean venv and run the two commands that
   changed. `pip` may reach a mirror that lags; pass `--index-url https://pypi.org/simple` to
   tell the difference between "not published" and "not mirrored yet".
7. Move the `v1` tag to this commit (`git tag -fa v1 -m "…" <commit>` then `git push -f origin v1`).
   `v1` is an alias, not a pin: the version a `uses: …@v1` job installs is the `version` default
   written inside `action.yml`, so leaving the tag behind ships 0.4.113 to everyone who copied
   the README snippet — found on 2026-11-30 with `raw.githubusercontent.com/…/v1/action.yml`
   still saying `default: "0.4.113"` after 0.4.114 was on PyPI. Confirm after the push that
   `…/v1/action.yml` carries the new default; the test above only covers `main`.

## What this does not change

Exit codes, the fact-key vocabulary, and the rule that a warning-shaped line stays counted as
noise rather than promoted to "worth a look". Those are the parts other people's CI depends on;
a release that changes them needs a section of its own saying so.
