# Eleven rules that never fired

> From the tool: `pip install servediff` — then `servediff show run.log` answers the same question about your log, with line numbers.

`servediff` reads a startup log with a table of 240 regular expressions. Each one is
paired with the fact it emits: `Using (\S+) attention backend` becomes
`backend.attention`, `Capturing CUDA graphs \(([^)]+)\)` becomes `cuda_graph.captured`.
The table is the parser. If a pattern is wrong, the fact is simply absent — and "absent"
is the answer the tool gives for a hundred legitimate reasons.

So: which of the 240 have ever matched a line of the corpus? Until today, nothing said.

```
$ python tools/rule_coverage.py --repo .
99 log(s), 6962 line(s), 240 rule(s)
 64        0  Memory after warmup: ([\d.]+) GiB free, ...
133        0  We must use the `spawn` multiprocessing start method
158        0  Using (Eagle\d*) auxiliary layers from config: (.+)$
159        0  Overriding draft model max model len from (\d+) to (\d+)
160        0  argument '(\w+)' currently has no effect in [\w ]+frontend, ignoring
164        0  CUDA error \((.+?)\): (.+)$
171        0  FlashInfer resolved query dtypes: (.+)$
176        0  Module (\S+) was found but failed to import
177        0  ImportError: (\S+): cannot open shared object file
195        0  Disable prefill CUDA graph because
199        0  Capture cuda graph end\. Time elapsed: ([\d.]+) s
229 rule(s) fired, 11 never matched a line of this corpus
```

Eleven. Three of them are written for a message a server prints only after something has
already gone wrong: a CUDA `illegal memory access`, a `libcudart.so` that would not import,
a `Module ... was found but failed to import`. The other eight are ordinary lines whose exact
wording no paste here happens to contain — the after-warmup memory line, the `spawn`
start-method warning, an Eagle auxiliary-layer count, a draft model length being overridden,
the Rust frontend's ignored-`argument` notice, `FlashInfer resolved query dtypes`,
`Disable prefill CUDA graph because` and `Capture cuda graph end`.

The first three are exactly the lines people paste into bug reports when their server will not
start, and none of them has happened in this corpus: the rule that reads a CUDA illegal memory
access has never been run against one.

A rule that never fires is indistinguishable, from the outside, from a rule that works.
Both produce no fact on every log you have. The difference only shows up on the one log
that needed it, where one of them silently prints nothing.

## Two ways the number moves, and only one of them means a rule got tested

The first: membership changes while the count stays put. The pair that reads *your KV cache
does not fit* — positions 66 and 67 as the table then stood — left the list while it still
read fourteen, because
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
next to it. New rules kept arriving already dead, so three leaving did not move the total.

The second: the count itself falls, and that is the reading worth trusting. Three failure
rules sat in the fourteen until pastes for exactly those failures landed in the corpus:
`Worker proc ... died unexpectedly` now fires on `49101-torchstore-exception-header.log`,
`WorkerProc hit an exception` on `51297-rfc3339-prefixed-traceback.log`, and the OOM
allocation line on the 39 `memory allocation failed with OOM on device 0` lines inside
`54559-stall-after-oom-burst.log`. Fourteen became eleven for that reason and no other. A
count is not evidence that the gap is closing; the names are.

## What the tool does

The walk is deliberately not a second implementation. For each line it goes through
`_normalize()` and `_rules_for()` — the same calls `parse()` makes — and counts the rules
whose `pattern.search(line)` returned a match. The number it prints for a rule is therefore
the number of corpus lines that rule would have fired on during a real parse, not the number
a parallel regex loop would.

`--json` prints the whole table with the patterns, for the test.

## Keeping the gap honest

Counting the gap is half the job. The other half is that the gap must not grow quietly, so
`tests/test_rule_coverage.py` holds one synthetic line for each of the eleven — written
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
- No version bump: the shipped parser is unchanged. 309 tests pass on this tree.
