# "3.35 GiB KV cache is needed" — the log already holds all three numbers

> From the tool: `pip install servediff` — then `servediff show run.log` answers the same question about your log, with line numbers.

This is the most common vLLM startup failure that is not an OOM. You asked for a long
context, the weights and the CUDA graphs loaded fine, and then the engine refuses to start
because the KV cache it would need at that length does not fit beside everything else:

```
ValueError: To serve at least one request with the model's max seq len (36000), (3.35 GiB KV cache is needed, which is larger than the available KV cache memory (3.18 GiB). Based on the available memory, the estimated maximum model length is 34112. The KV cache gets what is left after the model, its activations, CUDA graphs and warmup within `gpu_memory_utilization`=0.85; ... See https://docs.vllm.ai/en/latest/configuration/conserving_memory/ for more details.
```

Three numbers in one sentence: **36000** (what you asked for), **3.35 GiB** (what that would
cost in cache), **3.18 GiB** (what was left for the cache), and **34112** (the length the
card can actually serve. That is the whole diagnosis, and it is printed by the process that
failed, before anything exits.

## What `servediff show` prints

```
$ servediff show 71142-qwen3-nvfp4-kv-shortfall.log
kv_cache.available_gib           3.18                                                         line 1
kv_cache.needed_gib              3.35                                                         line 1
model.max_len_fit                34112                                                        line 1
startup                          failed                                                       line 1
startup.error                    ValueError: To serve at least one request with the model'... line 1
```

Five rows, one line each claimed from one physical line — the message is not split across
lines by a formatter, so every fact points at `line 1`. That matters when you have forty
thousand lines of startup noise: the fact is pinned to a line you can open, not to a
paragraph you have to re-read.

`startup failed` is derived, not printed: there is an error line and no ready line, and
nothing else in the file says the server came up.

## The three numbers are one equation

The engine's arithmetic is, roughly, `needed = max_model_len × per-token cost`, and
`fit = available × (1 / per-token cost)`. So the log's own numbers should agree with each
other:

```
3.18 GiB / 3.35 GiB × 36000 = 34173 tokens
```

The message says 34112. The 61-token difference is rounding in the printed GiB — two
decimals on 3.35 and 3.18 is enough to move the estimate. That is worth knowing before you
treat any of these three numbers as exact: they are a sizing argument, not a measurement.

The gap that has to be closed is the other pair: **0.17 GiB**. At the same per-token cost
that is about 1 800 tokens of context — 36 000 down to 34 112 — or you find 0.17 GiB
somewhere else in the memory split.

## What it does not tell you

It does not tell you *what* took the 0.17 GiB. The rule reads the refusal, not the memory
plan: weights, activations, CUDA graph captures, warmup, the vision encoder's buffers — all
of it is already subtracted before "available" is printed, and the message does not break
the subtraction down.

The reporter of
[vllm#71142](https://github.com/vllm-project/vllm/issues/71142) found the missing piece by
reading code, not the log: the vision encoder's `pos_embeds` staying referenced through the
remaining vision blocks, holding memory that the sizing pass assumed was gone. A log diff
cannot show you a reference count. What it can show you is whether the same flags on another
build (or another card) print a different `available` — and that is the question to ask
first, because it separates "this model never fit here" from "this build stopped fitting
where the last one did".

## Where to look next

- `servediff explain kv_cache.available_gib` and `… needed_gib` say what each side means and
  what it cannot answer — in 0.4.117 both fall back to the `kv_cache` family page; the per-key
  entries ship with the next release. `model.max_len_fit` is the length at the concurrency the
  message assumes, not at your `--max-num-seqs`.
- If you have two failing runs — say one before a fix and one after — `servediff diff a.log
  b.log` puts `available_gib`, `needed_gib` and `max_len_fit` in one table and marks the ones
  that moved, so "the fix bought 0.2 GiB" is a row, not an impression.
- If your run is a different failure (OOM at request time, a hung EngineCore, a worker that
  died), `servediff audit run.log` lists the lines it read nothing from — the honest way to
  find out whether the tool missed your fact or your log really does not contain it.

The fixture behind this post is
`tests/fixtures/vllm-issue-2026-12/71142-qwen3-nvfp4-kv-shortfall.log`, with its provenance
file next to it saying what was cut and why. The message is copied whole, including the
advice at the end, because that advice names the only four knobs that can close the gap.
