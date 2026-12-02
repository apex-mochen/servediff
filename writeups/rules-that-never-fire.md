# Fourteen rules that never fired

> From the tool: `pip install servediff` — then `servediff show run.log` answers the same question about your log, with line numbers.

`servediff` reads a startup log with a table of 199 regular expressions. Each one is
paired with the fact it emits: `Using (\S+) attention backend` becomes
`backend.attention`, `Capturing CUDA graphs \(([^)]+)\)` becomes `cuda_graph.captured`.
The table is the parser. If a pattern is wrong, the fact is simply absent — and "absent"
is the answer the tool gives for a hundred legitimate reasons.

So: which of the 199 have ever matched a line of the corpus? Until today, nothing said.

```
$ python tools/rule_coverage.py --repo .
71 log(s), 6802 line(s), 199 rule(s)
 64        0  Memory after warmup: ([\d.]+) GiB free, ...
 66        0  \(([\d.]+) GiB KV cache is needed, which is larger than ...
 67        0  the estimated maximum model length is (\d+)
133        0  We must use the `spawn` multiprocessing start method
158        0  Using (Eagle\d*) auxiliary layers from config: (.+)$
...
185 rule(s) fired, 14 never matched a line of this corpus
```

Fourteen. Every one of them was written for a message a real server prints when something
has gone wrong: a CUDA illegal-memory-access line, a `libcudart.so` that would not import,
a `Module ... was found but failed to import`, `Worker proc ... died unexpectedly`, the
`spawn` start-method warning, the two "your KV cache does not fit" messages, `Disable
prefill CUDA graph because`.

Those are exactly the lines people paste into bug reports when their server will not start.
The corpus is seventy-one startup logs collected from public issues — and not one of them
happened to fail in those fourteen particular ways. The rule that reads a CUDA OOM had
never been run against a CUDA OOM.

A rule that never fires is indistinguishable, from the outside, from a rule that works.
Both produce no fact on every log you have. The difference only shows up on the one log
that needed it, where one of them silently prints nothing.

## What the tool does

The walk is deliberately not a second implementation. For each line it goes through
`_normalize()` and `_rules_for()` — the same calls `parse()` makes — and counts the rules
whose `pattern.search(line)` returned a match. The number it prints for a rule is therefore
the number of corpus lines that rule would have fired on during a real parse, not the number
a parallel regex loop would.

`--json` prints the whole table with the patterns, for the test.

## Keeping the gap honest

Counting the gap is half the job. The other half is that the gap must not grow quietly, so
`tests/test_rule_coverage.py` holds one synthetic line for each of the fourteen — written
from the message the rule was built for, not from the regex:

```
Memory after warmup: 3.52 GiB free, 11.80 GiB committed to the KV cache,
0.75 GiB kept for transient activations; 910 KV cache blocks (4.10 GiB) fit
within the requested 15.00 GiB. Torch may reserve up to 2.00 GiB
```

Each line asserts the pattern matches *and* that parsing it emits the expected key with the
expected value — `kv_cache.after_warmup_free_gib = 3.52`, not merely "something matched".
A third test closes the loop: the set of rules with zero corpus hits must equal the set this
file has a line for.

That is the part that matters later. Add a rule for a message no fixture contains and that
test fails, naming the position:

```
the rules with no corpus hits changed: new without a line: [187], ...
```

You can still add the rule. You cannot add it dead.

## The change

- `tools/rule_coverage.py` — counts hits per rule position over `tests/fixtures`, prints the
  zero-hit positions, `--json` for the table.
- `tests/test_rule_coverage.py` — 14 synthetic lines with expected facts, plus the set
  equality test above.
- No version bump: the shipped parser is unchanged. 233 tests pass on `21ceecf`.
