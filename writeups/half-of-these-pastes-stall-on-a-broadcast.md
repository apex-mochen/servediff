# Half of these pastes stall on a shared-memory broadcast

I keep a corpus of real server logs pasted into vLLM issues — 70 blocks, taken from about
30 threads between October and December 2026, each one a verbatim paste of a startup, a
crash, or the tail of a hang. Nothing synthetic. (The same corpus drives the survey in
[seventy real pastes](seventy-real-pastes.html), which counts how many *lines* are still
unreadable.)

This page asks a different question: across those 70 blocks, **which settings actually
show up**, and what do their values look like? Read with servediff 0.4.129, the corpus
yields 145 distinct facts. A block is a fragment more often than a full log — the median
block carries 4 facts, the largest 63.

## The number that repeats

36 of the 70 blocks print a shared-memory broadcast stall:

| | |
|---|---|
| blocks that print `shm.broadcast_stalls` | 36 / 70 |
| distinct stall counts | 1, 2, 3, 4, 5, 8, 15, 16, 49 |
| distinct accumulated waits, in seconds | 60, 120, 180, 240, 300, 480, 900, 960, 2940 |
| blocks whose accumulated wait exceeds 60 s | 22 / 70 |
| largest accumulated wait | 2940 s — 49 waits of 60 s each |

The two facts are a pair on purpose: `shm.broadcast_stalls` counts how many times the
warning appears, and `shm.broadcast_wait_s` sums the seconds. One warning is noise. The
same warning printed 49 times, 60 seconds apart, is 49 minutes of a startup that is not
progressing — and the single line that says so looks like every other warning in the log:

```
INFO 11-14 03:21:22 [shm_broadcast.py:878] No available shared memory broadcast block
found in 60 seconds. This typically happens when some processes are hanging or doing
some time-consuming work (e.g. compilation, weight/kv cache quantization).
```

That is the whole difficulty. The wording is informational, the trailing sentence offers
three benign explanations, and nothing in it says *how many times* it has already been
printed. The count is the diagnosis: one is a slow compile, 49 is a rendezvous that never
happened. vllm#67598's paste is the 49.

That same broadcast is what vllm#54559 died on. That thread carries a diagnostic comment
on it and still no `df -h /dev/shm` output — the one measurement that would separate a
full `/dev/shm` from a slow rendezvous. Two of the blocks here are that issue's own pastes,
both at 16 stalls and 960 s.

## The failure string varies; the shape does not

19 of the 70 blocks print a startup failure, in 12 distinct wordings:

- `AssertionError: fp8 tensor core is not supported`
- `EngineDeadError: EngineCore encountered an issue`
- `RuntimeError: DeepEP error: timeout`
- `RuntimeError: Engine core initialization failed`

Four unrelated causes, one shape: a worker dies, the coordinator restates it, and the log
ends. `startup.error` keeps the first sentence and drops the wrapper, so two blocks from
different bugs diff cleanly — and two blocks with the *same* wrapper but a different inner
sentence no longer look identical.

## What it still cannot read

19 of the 70 blocks yield **zero** facts. They are not failures of the reader in the
interesting sense; they are 5-to-42-line fragments — a bare stack trace, a `nvidia-smi`
dump, four lines of a hung process. servediff reads settings, and a fragment often
contains none. Stating that plainly matters more than moving the number: the corpus
survey's remaining 230 unreadable lines live mostly in blocks like these.

## What this does not say

It does not say shared-memory broadcasts are the most common vLLM failure. The corpus is
what I chose to collect, from threads I was already reading, and a paste with a
`shm_broadcast` warning is easier to notice than one without. It says that when you have
two of these logs in front of you, the stall count and the accumulated wait are comparable
numbers — and that until this corpus existed, nobody had counted them.
