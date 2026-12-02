# Where this log came from

- **Source**: https://github.com/vllm-project/vllm/issues/51297 — a paste that was collected by
  a container runtime rather than copied from a terminal, so every line starts with an
  RFC3339 timestamp: `2026-08-05T18:07:02.262698603Z (Worker_TP2 pid=811) ERROR …`.
- **Verbatim, eight lines** taken from the middle and the end of one capture: the JIT warning
  at line 1, `WorkerProc hit an exception` (line 13), the first traceback frame pair (14–17),
  the `RuntimeError: Triton Error [CUDA]: an illegal memory access` line (143), and the 60 s
  watchdog (318). The frames between them are elided — the issue's own paste repeats the same
  six lines per rank.
- **Why these lines**: until 0.4.124 the timestamp stripper consumed three fraction digits and
  left `698603Z` glued to the message, so the traceback's own frames no longer matched the
  noise patterns and `audit` called them worth a look. Across the 70 probed pastes that prefix
  hid 286 lines — 27 % of everything `audit` was asking a reader to look at.
- **What it resolves**: `startup failed`, `startup.error WorkerProc hit an exception (see
  worker stack)`, `shm.broadcast_stalls 1`, `shm.broadcast_wait_s 60`,
  `kernel.jit_during_inference _zero_kv_blocks_kernel` — and `audit` now reports the five
  unread lines as noise instead of two of them as worth a look.
- **What it cannot say**: which kernel made the illegal access. The frames are elided here; the
  full paste's stack is 100+ frames through flashinfer's JIT wrapper.
