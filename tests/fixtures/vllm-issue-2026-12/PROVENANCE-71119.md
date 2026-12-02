# Where this log came from

- **Source**: https://github.com/vllm-project/vllm/issues/71119 — "[Bug]: Startup hangs with
  `--enable-eplb` + MTP speculative decoding + pipeline parallelism (Qwen3-Next-80B-A3B-Instruct-FP8,
  no error, ends in 600 s engine-ready timeout)", opened 2026-12-01, 4×H200, 0.34.1rc1 nightly.
- **Verbatim, three lines.** The KV line and the two watchdog lines are copied from the issue's
  `text` block character for character — same tags, same `12-01 08:46:34` / `08:47:34`
  timestamps, same 275-character watchdog text. The issue elides the repeating watchdogs with
  a `...` line; that elision is not here either.
- **Why these three lines**: they carry the tag shape vLLM 0.34 actually prints —
  `(EngineCore_DP0) INFO …`, with **no ` pid=`**. The concurrent-wait collapse added in 0.4.118
  keyed on the tag it knew (`(EngineCore_DP0 pid=671)`), so under this shape two DP engine
  cores, each reporting one 60 s interval for the same minute, still added up: the same log
  read as `120` where the run was stuck for `60` — the exact error 0.4.118 set out to remove,
  surviving in the other half of the tag space.
- **What it resolves**: `shm.broadcast_stalls 2`, `shm.broadcast_wait_s 60`, and the note that
  the two intervals come from two processes waiting at the same time. `kv_cache.memory_gib
  116.38` is here only because the KV line is the one line that shows where in the startup the
  wait begins: rank 0 logs the memory at `08:46:34`, the first watchdog fires at `08:47:34`,
  exactly one interval later.
- **What it cannot say**: it cannot say which worker stopped feeding the broadcast, or whether
  the stall ever ended — the issue's own run ends in the 600 s `TimeoutError` after ten of
  these intervals. Three lines answer "how long, how many processes, starting when". The
  issue's variant table (PP>1 + EPLB + MTP together, each alone starts) is not in this file.
