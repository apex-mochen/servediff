# Where this log came from

- **Source**: https://github.com/vllm-project/vllm/issues/49101 — a TP=4 DeepSeek server whose
  engine died during startup; the reporter pasted the worker traceback plus the shutdown
  cascade that follows it.
- **Verbatim, three lines** (not contiguous in the paste, kept in original order): the same
  `Failed: Cuda error /workspace/csrc/custom_all_reduce.cuh:455 'invalid argument'` twice
  (lines 49 and 50, two workers), then one rank's
  `[rank3]:[W719 14:32:42.608572214 ProcessGroupNCCL.cpp:1826] … Failed to check the "should
  dump" flag on TCPStore, (maybe TCPStore server has shut down too early), with error:
  Connection reset by peer`.
- **Why these**: the first two lines are the fault — a custom all-reduce call returning
  `invalid argument` at a known line of the kernel source — and until 0.4.127 they were
  "worth a look", i.e. unreadable. The third is the same store failure `dist.store_error`
  already reads from `[c10d] recvValue failed …`, printed by a different prober (NCCL's
  heartbeat asking whether it should dump), so it belongs to the same fact.
- **What it resolves**: `kernel.cuda_error` (`invalid argument (custom_all_reduce.cuh:455)`)
  and `dist.store_error` (`should-dump flag: Connection reset by peer`).
- **What it cannot say**: which rank's all-reduce failed first. The two identical lines carry
  no rank prefix, so they read as one value seen twice, not as an ordering.
