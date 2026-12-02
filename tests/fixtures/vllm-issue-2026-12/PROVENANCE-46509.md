# Where this log came from

- **Source**: https://github.com/vllm-project/vllm/issues/46509 — a wide-EP prefill pod
  (`wide-ep-llm-d-prefill-0`) with DeepEP that never produced a first token, pasted with
  `kubectl logs` pod prefixes intact.
- **Verbatim, four lines** (lines 2–5 of the paste, rank 7's four streams):
  `DeepEP timeout check failed: rank = 7, thread = 0, value = 1024)` then `thread = 1`,
  `thread = 2`, `thread = 3` with `value = 0`.
- **Why these**: this is the only line in the paste that says *where* the run was stuck — the
  dispatch/combine watchdog on one rank's four streams — and before 0.4.127 all four were
  "worth a look" even though they are one structured message.
- **What it resolves**: `moe.deepep_timeout` with one value per stream
  (`rank 7 thread 0 (value 1024)` … `thread 3 (value 0)`).
- **What it cannot say**: whether the peer rank ever arrived. Only rank 7 prints here, so the
  paste cannot distinguish "everyone stuck" from "rank 7 stuck alone".
