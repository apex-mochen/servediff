# Where this log came from

- **Source**: https://github.com/vllm-project/vllm/issues/69890 — "[Bug][SM120] CUDA graph
  capture hangs at startup on SM120 (shm_broadcast 60s loop), --enforce-eager works",
  RTX 6000D (SM120), 8 cards, PCIe only, nightly wheel `0.34.1rc1.dev119+g93873e7ac`.
- **Verbatim, three lines.** Two `(EngineCore pid=422)` watchdog lines and the one line the
  reporter calls "the last meaningful line before the spin". The issue elides the rest of the
  loop with `(repeats every 60 s)`, and that elision is not here — this file holds the two
  intervals the issue quotes.
- **Why these three lines**: the issue reduces a hang to exactly one configuration decision —
  `Breakable CUDA graph enabled`, the path vLLM 0.34 turns on by default. Before 0.4.122 the
  parser read the two watchdogs and dropped that line, so `audit` called it
  "1 line(s) worth a look — no rule reads them", and a `diff` between the reporter's default run
  and their `VLLM_USE_BREAKABLE_CUDAGRAPH=0` run would have said nothing changed on the one path
  that did.
- **What it resolves**: `cuda_graph.breakable enabled`, `shm.broadcast_stalls 2`,
  `shm.broadcast_wait_s 120` — the two intervals come from one process, so 120 s is the wall
  clock and the note says the sum is a floor.
- **What it cannot say**: nothing here dates the intervals or names the SM120 kernel that
  refuses to capture. The issue's own variant table (default hangs, `VLLM_USE_BREAKABLE_CUDAGRAPH=0`
  hangs, `--enforce-eager` serves at 63,065 KV tokens but 8× slower) is not in this file.
