# Where this log came from

- **Source**: https://github.com/vllm-project/vllm/issues/70943 — an Ascend 910B run of a
  DeepSeek-family model whose decode loop hung; the paste is a series of HCCL warnings from
  torch_npu's `ProcessGroupHCCL`.
- **Verbatim, four lines** (lines 2–5 of the paste, one device, four collectives in
  sequence): `Process group work ALLGATHER, seq_num 3585936 dispatch timeout. device 3: the
  current working operator name is aclnnDynamicQuantV2.` then `ALLTOALL_BASE` (3585937),
  `REDUCE_SCATTER` (3585938), `ALLGATHER` (3585939), all on device 3 and all inside the same
  `aclnnDynamicQuantV2`.
- **Why these**: the operator name is the diagnosis — four different collectives timing out
  while the device sits in one quant kernel means the collective never launched. Before
  0.4.127 each of these was "worth a look" and the operator they share was invisible.
- **What it resolves**: `hccl.dispatch_timeout`, one value per collective/seq_num
  (`ALLGATHER seq_num 3585936 on device 3 (inside aclnnDynamicQuantV2)` …).
- **What it cannot say**: how long the wait was. The line has a wall-clock stamp but no
  timeout duration, and `seq_num` is a counter, not time.
