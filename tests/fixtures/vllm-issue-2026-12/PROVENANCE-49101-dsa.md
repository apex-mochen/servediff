# Where this log came from

- **Source**: https://github.com/vllm-project/vllm/issues/49101 — the TP=4 DeepSeek run whose
  engine died during startup (also the source of the custom-all-reduce fixture).
- **Verbatim, one line** (line 28 of the paste): `(Worker_TP0 pid=10048) INFO 07-19 14:31:15
  [indexer.py:297] DSA indexer decode path: use_flattening=True (next_n=8,
  use_fp4_indexer_cache=False)`.
- **Why these**: the same line in vllm#48809 reads `use_flattening=False (next_n=2, …)` — two
  runs with identical flags and a different decode kernel. Before 0.4.129 it was unreadable, so
  that difference could not be shown by a diff.
- **What it resolves**: `kernel.dsa_indexer`.
- **What it cannot say**: which path is faster, or which was chosen automatically. The line
  reports the decision, not the reason for it.
