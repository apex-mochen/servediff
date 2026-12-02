# Where this log came from

- **Source**: https://github.com/vllm-project/vllm/issues/45447 — a CPU-only box (no GPU) that
  the reporter could not start, pasted as a fenced block of import-time lines.
- **Verbatim, two lines.** `INFO 06-12 20:06:12 [importing.py:46] Triton is installed but 0
  active driver(s) found (expected 1). Disabling Triton to prevent runtime errors.` and the
  WARNING at `[importing.py:58]` `Triton is installed, but doesn't include CPU backend.
  Disabling Triton.`
- **Why these two**: together they are two different reasons Triton was switched off in the same
  run — no driver, and a wheel without the CPU backend. The first already produced
  `triton.drivers 0 active`; the second was unread until 0.4.125, so `audit` asked a reader to
  look at it and `show` could not say why the kernel set had shrunk.
- **What it resolves**: `triton.drivers 0 active (Triton disabled)`,
  `kernel.triton_disabled no CPU backend in this build`.
- **What it cannot say**: which kernels that removed. The later `Model runner v1 requires
  Triton; using the v0 runner instead` line is a separate fact, and this file does not carry it.
