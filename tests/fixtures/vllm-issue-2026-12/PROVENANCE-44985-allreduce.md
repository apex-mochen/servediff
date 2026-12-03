# Where this log came from

- **Source**: https://github.com/vllm-project/vllm/issues/44985 — a TP=2 Qwen3.5 run that opened
  with a `root:tw_eval#` command and then lost FlashInfer's all-reduce to a build failure.
- **Verbatim, nine lines** (lines 1, 37, 38, 59, 62, 64, 67, 71, 72 of the paste): the shell
  prompt, `Using FlashInfer GDN prefill kernel (requested=auto, head_k_dim=None)` and its
  JIT-compile warning, `Auto-selected flashinfer allreduce backend: trtllm`, then
  `Failed to initialize FlashInfer All Reduce workspace: Ninja build failed. Ninja output:`, one
  `[1/1] c++ …cuda.o -shared … -o …so` compile line and the `ninja: build stopped` tail, the
  linker line `ld: cannot find -lcudart: No such file or directory`, the norm-fusion failure on
  `backend=trtllm`, and `… allreduce-norm fusion will be disabled.`
- **Why these**: the build log is 12 lines of ninja noise whose only information is the
  `-lcudart` miss at the end; the four meaningful lines are the outcome, the cause, and the two
  consequences. `backend.allreduce_flashinfer` (an existing key) still says `trtllm` — the
  selection happened, the build failed after it.
- **What it resolves**: `kernel.flashinfer_allreduce` (four values), plus
  `backend.allreduce_flashinfer` and `gdn.prefill_kernel` from the older rules.
- **What it cannot say**: whether the run then fell back to NCCL all-reduce. No line names the
  fallback, so absence of the fused path is all this paste shows.
