# Where this log came from

- **Source**: https://github.com/vllm-project/vllm/issues/60928 — a two-rank run whose drafter
  kernel failed to load, pasted together with the p2p pairing table.
- **Verbatim, five lines** (lines 1–4 and 6 of the paste): `rank 1: WorkerProc hit an exception:
  drafter kernel load failed`, then `rank 0: op 3020 paired with peer op 4000`,
  `rank 1: op 4000 paired with peer op 3020`, `rank 0: op 3021 paired with peer op 4001`, and
  `exit codes: [0, 0]`.
- **Why these**: the worker's sentence names the failure and the rank, which the
  `multiproc_executor`-prefixed rule could not read; the pairing table is the send/recv op map
  that a hang would be diagnosed against, and it was unreadable before.
- **What it resolves**: `startup.error` (`drafter kernel load failed (rank 1)`) and
  `dist.op_pairs` (one value per rank/op); `exit codes: [0, 0]` is noise.
- **What it cannot say**: why the drafter kernel failed to load, or whether the pairing is
  consistent — the table has to be complete to check that, and this paste is truncated.
