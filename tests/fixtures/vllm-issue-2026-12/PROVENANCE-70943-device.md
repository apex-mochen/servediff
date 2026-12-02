# Where this log came from

- **Source**: https://github.com/vllm-project/vllm/issues/70943 — the same Ascend 910B paste as
  `70943-hccl-dispatch-timeout.log`, but the device-side half of it: the `TraceBack` block the
  HCCL warnings sit above.
- **Verbatim, five lines** (lines 27, 28, 29, 35, 36 of the paste): seven `The error from device(
  chipId:3, dieId:0), serial number is 1 … 7, notify wait timeout occurred during task execution,
  … timeout=204s.` (this file keeps the first two and the `Error task reported by the device
  stream.[FUNC:ProcessStarsWaitTimeoutErrorInfo]…` header between them), then
  `serial number is 8, sqe error occurred during task execution, …`, then the host-side
  `An timeout occurs when the Notify register waits for execution. Waiting peer rank: 3; … tag[
  ReduceScatter_group_name_StringReduceScatterFastDoubleRingFor91093Executor_device]`.
- **Why these**: the seven notify waits differ only in serial number, stream, sq, task and notify
  ids — values that move on every copy of one fault — so they read as one finding per rank rather
  than seven. The sqe error is a second fact because there is no deadline: the submission never
  ran.
- **What it resolves**: `hccl.device_error` (`notify wait timeout 204s (chip 3 die 0)`, `sqe error
  (chip 3 die 0)`) and `hccl.notify_wait` (peer rank plus the collective tag).
- **What it cannot say**: which rank the report belongs to. These lines carry a chip and a die,
  no rank, and the peer rank named is the rank being waited on — not the rank printing.
