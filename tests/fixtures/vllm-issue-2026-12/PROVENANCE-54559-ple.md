# Where this log came from

- **Source**: https://github.com/vllm-project/vllm/issues/54559 — the TP=2 PLE-offload run whose
  shared-memory broadcast never got a block (the issue this repo has a diagnostic comment on).
- **Verbatim, four lines** (lines 42, 46, 47, 48 of the paste): TP1's
  `PleOffload: registered 1 PleOffloadLayer(s) (dp_rank=0, tp_rank=1, ipc_addr=ipc:///tmp/…)`,
  the PLE worker's `GPU worker 1 registered (dp_rank=0, tp_rank=1,
  layers=['language_model.model.layers.1.ple.ple_embedding'])`, then TP0's pair of the same two.
- **Why these**: each registration is printed twice — once by the connector, once by the worker —
  and the connector's line is the one that names the tp rank that registered. The IPC address
  carries a per-run UUID, so it is dropped.
- **What it resolves**: `transfer.ple_offload` (`1 layer(s), tp 0` / `1 layer(s), tp 1`); the
  worker's twin lines are noise.
- **What it cannot say**: whether the layers were healthy after registration. Registration
  succeeds here; the run still died on the broadcast.
