# Where this log came from

- **Source**: https://github.com/vllm-project/vllm/issues/46933 — a TP=2 run with KV offloading
  whose startup prints the connector base class, the custom all-reduce registration and the CPU
  pin-buffer warmup.
- **Verbatim, five lines** (lines 67, 77, 84, 86, 93 of the paste): `(Worker_TP0 pid=4135343)
  INFO 06-27 19:49:54 [custom_all_reduce.py:213] Registering 0 cuda graph addresses`,
  `(Worker_TP0 pid=4135343) WARNING 06-27 19:49:56 [base.py:190] Initializing KVConnectorBase_V1.
  This API is experimental and subject to change in the future as we iterate the design.`, then
  TP0's `Allocating 18 CPU tensors...`, TP1's `Starting to pin memory in background...` and TP0's
  `Completed CPU memory pinning: 18 tensors pinned in 0.491 s`.
- **Why these**: `0 cuda graph addresses` is a real answer about the decode path (no captured
  graph, so the un-captured all-reduce runs every step), and `KVConnectorBase_V1` is which API
  generation the engine built. The three pin lines are one process — count, start, duration —
  and the duration moves between runs of the same build.
- **What it resolves**: `kernel.custom_allreduce_graphs` (`0 addresses`), `transfer.kv_connector`
  (`KVConnectorBase_V1`); the pin lines are noise.
- **What it cannot say**: whether custom all-reduce was enabled at all. `Registering 0 …` is what
  a disabled path also prints when it still enters the registration function.
