# Where this log came from

- **Source**: https://github.com/vllm-project/vllm/issues/44985 — a `torch.compile` run pasted
  as a fenced startup block, two of whose lines are the compile-cache read.
- **Verbatim, two lines**: `(Worker_TP0 pid=2952888) INFO 06-09 01:36:11 [backends.py:292]
  Directly load the compiled graph(s) for compile range (1, 8192) from the cache, took 6.333 s`
  and the same at 01:36:11 for `(8193, 16384)`, `took 6.432 s`.
- **Why these**: the range says which graph was reused. The number of seconds does not — two
  runs of the same box differ by seconds on a cache hit, so the fact drops it and keeps the
  range. Before 0.4.126 the pair sat in "worth a look" next to the line that *writes* the cache
  (`compile.cached_range`), which was already read.
- **What it resolves**: `compile.cached_range` `(1, 8192)` and `(8193, 16384)`.
- **What it cannot say**: whether the read succeeded for every rank. Each rank prints its own
  line and this paste keeps one worker's.
