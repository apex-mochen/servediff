# The line that lied: a pasted `print(f"…")` read as a startup failure

A diff tool has two ways to be wrong, and they are not equally bad.

Missing a fact shows up as `<absent>` — visibly nothing, and the reader knows to go look
themselves. Inventing one shows up as a normal row, indistinguishable from a value a server
really printed. For a tool whose entire output is "here is what the log said", the second
failure is the one that costs trust, and until this week `servediff` had it.

## What it reported

sglang#48919 is not a server log. The reporter pasted 49 lines of a Python test snippet —
weight-loading checks for compressed-tensors and ModelOpt NVFP4 — into the issue body. Two
of those lines are

```
except ValueError as e:
    print(f"compressed-tensors: ValueError: {e}")
```

The second one matches the rule that reads an exception out of a log line: the line ends
with `ValueError: …`, and the rule has no way to know it is a `print` statement rather than
a traceback. So `servediff show` answered, with full confidence:

```
startup          failed
startup.error    ValueError: {e}")        line 36
```

A file that contains no server at all was reported as a server that died, with an error
message that is half a Python expression. Put that next to a healthy log in a diff and the
table reads "this run failed, that one didn't" — the most expensive kind of wrong, because
it is the answer the reader came for.

## The tell

The value contained `{e}`.

That is the whole insight, and it is a property, not a heuristic: **a message a server raised
cannot contain an unexpanded format field.** If braces with a bare name inside them survive
into the text, the text was never evaluated — it is source code that was printed, pasted, or
echoed. `{e}`, `{exc}`, `{msg}`, `{kwargs}` all say the same thing: nothing happened here yet.

So 0.4.130 stops at the emission point. When a rule wants to report `startup.error` and the
value contains such a field, the value is not emitted at all — and because `startup: failed`
is set by the same emission, the state no longer flips either. One guard, both symptoms.

```
$ servediff show sglang-48919-source-snippet.txt
…: no vLLM or SGLang configuration lines recognised
```

The real failures are untouched: `RuntimeError: UVA is not available` still reads as a
failure on line 28 of the log it came from, because a real message has no braces in it.

## Keeping it fixed

A guard at one emission point protects the facts that go through it today. What protects
tomorrow is a check that runs over the whole corpus — so the same shape is now invariant
number five of twelve:

```
$ python tools/invariants.py --repo .
ok    no unexpanded field            98 log(s)
```

Every string-valued fact in every log is scanned for `{name}`, `%s`, `%d`; dict and list
values are exempt, because those are built by the tool rather than quoted from a line. And
it has teeth — fed the 0.4.129 JSON for that file, it reports exactly what was wrong:

```
[('startup.error', 'ValueError: {e}")')]
```

## The part that is still uncomfortable

The corpus did not catch this. 98 logs, 302 fact keys, and the file sat in the corpus for
weeks reporting two facts, both wrong, while every test passed — because the tests assert
what a log *should* produce, and nobody had asserted what a file that is *not* a log should
produce. What caught it was building the error index page: seventeen startup strings, and
one of them had a template for a value.

The file is now `tests/fixtures/held-out-2026-11b/sglang-48919-source-snippet.txt` — out of
the corpus, because a corpus of logs cannot hold something whose correct reading is nothing,
and in the repository, because it is the regression material for the guard. The test that
reads it asserts no `startup` and no `startup.error`, and the second half of the same test
asserts that a real failure still reads as one.
