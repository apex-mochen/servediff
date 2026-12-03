# Where this log came from

- **Source**: https://github.com/vllm-project/vllm/issues/70943 — the same Ascend 910B paste as
  the other 70943 fixtures; this file is the kernel-launch cascade that follows the device-side
  report.
- **Verbatim, eight lines** (lines 37–44 of the paste): the wrapped second half of the notify
  message (`ring-NHR]; communication operator information: notify id:[…], stage:[0], remote
  rank:[3]; communicator: none.`), then
  `Failed to submit kernel task, retCode=0x7180003` /
  `kernel launch submit failed` /
  `rtsLaunchKernelWithHostArgs execution failed, reason=hccl other error` /
  `aclrtLaunchKernelWithHostArgs failed: 507001` /
  `Kernel launch from cache failed.` /
  `OpExecCache run fail.` /
  `This is an error in DynamicQuant launch aicore`.
- **Why these**: seven of the eight lines are one failure described at seven layers. The two that
  carry information are the return code and the reason (`hccl other error` plus acl `507001`).
- **What it resolves**: `hccl.kernel_submit` (`retCode 0x7180003`, `launch failed: hccl other
  error`); the rest is noise.
- **What it cannot say**: that `0x7180003` means the same fault on another Ascend generation. The
  code is this driver's; nothing in the paste pins it to a meaning.
