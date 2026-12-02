# Where this log came from

- **Source**: https://github.com/vllm-project/vllm/issues/60471 — "[Bug]: FlashInfer CUTLASS MoE OOM
  during serving after successful memory profiling (NVFP4, DP+EP)", opened 2026-10-07 against a
  pinned vLLM image (Nemotron-3-Super-120B-A12B-NVFP4, FlashInfer CUTLASS MoE, `--gpu-memory-
  utilization 0.9`). The reporter supplied the traceback himself, with paths stripped.
- **Not verbatim, and cut on purpose.** The issue's block is the full traceback — frame lines
  (`flashinfer/fused_moe/core.py:1529, in cutlass_fused_moe`, `FusedMoeRunner::getWorkspaceInfo`,
  `TVMFFIEnvTensorAlloc`) followed by torch's memory message. This fixture keeps only the two
  lines that carry numbers: the OOM request and the card it could not fit on. The frame lines are
  left out because they are Python/C++ stack frames rather than server output, and a fixture that
  ships them would make every one of them a line some rule has to read.
- **Why it is here**: it is the first real log in the corpus where torch's memory message is split
  over two physical lines. Every earlier fixture carries the one-line `OutOfMemoryError: …` form,
  so a rule bound to a single line reads the request and never the card — and on this report the
  card is the whole answer (the reporter lowered `--gpu-memory-utilization` to 0.9 and the run
  still died).
- **What it resolves**: `torch.oom_device 1`, `torch.oom_requested_mib 17909.76` (17.49 GiB),
  `torch.oom_free_mib 16240.64` (15.86 GiB), `torch.oom_total_gib 178.35`. The request does not fit
  what is free while PyTorch already holds 137.61 GiB and reserves 19.05 GiB unallocated — the
  fragmentation reading the reporter argued for, and why a smaller utilization fraction alone did
  not help.
- **What it cannot say**: the excerpt has no `ready` line, so the tool reports `startup failed`.
  That is all a file with no ready line supports; the issue says the OOM happened during serving,
  and the log alone neither confirms nor denies it.
