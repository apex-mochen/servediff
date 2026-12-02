# Where this log came from

- **Source**: https://github.com/vllm-project/vllm/issues/51297 — a speculative-decoding run
  that died with an illegal memory access, pasted through a container runtime (every line
  carries an RFC3339 prefix). This file is the fault and its advice block, taken verbatim.
- **Verbatim, eight lines**: `WorkerProc hit an exception.`, a `File …/gpu_model_runner.py`
  frame and the echoing source line, `torch.AcceleratorError: CUDA error: an illegal memory
  access was encountered`, then the four lines vLLM prints beneath it — `Search for
  \`cudaErrorIllegalAddress' in https://docs.nvidia.com/cuda/…`, `CUDA kernel errors might be
  asynchronously reported …`, `For debugging consider passing CUDA_LAUNCH_BLOCKING=1`,
  `Compile with \`TORCH_USE_CUDA_DSA\` …`.
- **Why these**: the four advice lines are identical under every CUDA fault, so they used to
  arrive as four findings per crash paste — twelve in this one alone, since the block repeats.
  The fault line is the fact; the advice is a hint to the reader.
- **What it resolves**: `startup failed`, `startup.error`, `kernel.cuda_error
  an illegal memory access was encountered`.
- **What it cannot say**: which kernel touched the bad address. CUDA reports that
  asynchronously and the stack above it is the draft-model call, not the fault.
