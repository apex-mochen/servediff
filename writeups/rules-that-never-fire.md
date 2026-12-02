# Fourteen rules that never fired

> From the tool: `pip install servediff` — then `servediff show run.log` answers the same question about your log, with line numbers.

`servediff` reads a startup log with a table of 203 regular expressions. Each one is
paired with the fact it emits: `Using (\S+) attention backend` becomes
`backend.attention`, `Capturing CUDA graphs \(([^)]+)\)` becomes `cuda_graph.captured`.
The table is the parser. If a pattern is wrong, the fact is simply absent — and "absent"
is the answer the tool gives for a hundred legitimate reasons.

So: which of the 203 have ever matched a line of the corpus? Until today, nothing said.

```
$ python tools/rule_coverage.py --repo .
73 log(s), 6805 line(s), 203 rule(s)
 64        0  Memory after warmup: ([\d.]+) GiB free, ...
133        0  We must use the `spawn` multiprocessing start method
158        0  Using (Eagle\d*) auxiliary layers from config: (.+)$
159        0  Overriding draft model max model len from (\d+) to (\d+)
160        0  argument '(\w+)' currently has no effect in [\w ]+frontend, ignoring
164        0  CUDA error \((.+?)\): (.+)$
171        0  FlashInfer resolved query dtypes: (.+)$
173        0  Worker proc .+? died unexpectedly
176        0  Module (\S+) was found but failed to import
177        0  ImportError: (\S+): cannot open shared object file
182        0  memory allocation failed with OOM on device (\d+) while trying to allocate ...
195        0  Disable prefill CUDA graph because
199        0  Capture cuda graph end\. Time elapsed: ([\d.]+) s
201        0  \) ERROR .*\[multiproc_executor\.py:\d+\] WorkerProc hit an exception
189 rule(s) fired, 14 never matched a line of this corpus
```

Fourteen. Most of them were written for a message a real server prints when something has
gone wrong: a CUDA illegal-memory-access line, a `libcudart.so` that would not import, a
`Module ... was found but failed to import`, `Worker proc ... died unexpectedly`, the `spawn`
start-method warning, `Disable prefill CUDA graph because`. A few are ordinary lines whose
exact wording no paste here happens to contain — an Eagle auxiliary-layer count, a draft
model length being overridden, `FlashInfer resolved query dtypes`.

Those are exactly the lines people paste into bug reports when their server will not start.
The corpus is seventy-three startup logs collected from public issues — and not one of them
happened to fail in those fourteen particular ways. The rule that reads a CUDA OOM has
never been run against a CUDA OOM.

A rule that never fires is indistinguishable, from the outside, from a rule that works.
Both produce no fact on every log you have. The difference only shows up on the one log
that needed it, where one of them silently prints nothing.

## Same count, different membership

Fourteen is also what this file said when it was written, which is worth being careful
about: the set changed underneath the number. The pair that reads *your KV cache does not
fit* — positions 66 and 67 — are gone from the list, because
[vllm#71142](https://github.com/vllm-project/vllm/issues/71142) pasted this into a public
issue:

```
ValueError: To serve at least one request with the model's max seq len (36000),
(3.35 GiB KV cache is needed, which is larger than the available KV cache memory
(3.18 GiB) ... the estimated maximum model length is 34112
```

One physical line, three numbers, and now three rules fire on real output instead of a
synthetic line: `kv_cache.needed_gib 3.35`, `kv_cache.available_gib 3.18`,
`model.max_len_fit 34112`. That paste lives in the corpus as
`tests/fixtures/vllm-issue-2026-12/71142-qwen3-nvfp4-kv-shortfall.log`, with its provenance
next to it. Meanwhile new rules arrived already dead, so the total did not move. A count is
not evidence that the gap is closing; the names are.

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
file has a line for. When a synthetic line's message finally shows up in a real paste, that
line has to leave the file — which is how positions 66 and 67 left it.

That is the part that matters later. Add a rule for a message no fixture contains and that
test fails, naming the position:

```
the rules with no corpus hits changed: new without a line: [187], ...
```

You can still add the rule. You cannot add it dead.

## The change

- `tools/rule_coverage.py` — counts hits per rule position over `tests/fixtures`, prints the
  zero-hit positions, `--json` for the table.
- `tests/test_rule_coverage.py` — one synthetic line per unreached rule with expected facts,
  plus the set equality test above.
- `tests/fixtures/vllm-issue-2026-12/71142-qwen3-nvfp4-kv-shortfall.log` — the paste that
  moved three rules off the list.
- No version bump: the shipped parser is unchanged. 276 tests pass on this tree.
