# Where this log came from

- **Source**: https://github.com/vllm-project/vllm/issues/57423 — a TP=8/EP=8 run whose startup
  is mostly FlashInfer autotune; pasted with `(Worker_TP0_EP0 pid=641)` prefixes.
- **Verbatim, two lines** (lines 3 and 4 of the paste, TP0 and TP6):
  `INFO 09-17 18:12:38 [kernel_warmup.py:356] Running FlashInfer autotune with 16384 tokens
  and token buckets (1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 768, 1024, 1280, 1536, 1792,
  2048, 2560, 3072, 3584, 4096, 8192, 16384).`
- **Why these**: the bucket set decides which request sizes have a tuned kernel and how long
  warmup takes; it is the same setting on every rank, so it should read as one value. Before
  0.4.127 the line was unreadable and the 22-bucket list was invisible to a diff.
- **What it resolves**: `kernel.flashinfer_autotune` (`enabled: 16384 tokens, 22 buckets`),
  the same key `Skipping FlashInfer autotune because it is disabled` already fills.
- **The likewise-noise lines in that paste** were not kept here: `[AutoTuner]: Tuning
  trtllm::fused_moe::gemmN:   N%| …` (a tqdm bar, moves per poll) and `[Autotuner]: Autotuning
  process ends` are covered by tests, not by a fixture.
- **What it cannot say**: per-bucket timings. Those are printed later, in seconds, and a
  duration is not a setting.
