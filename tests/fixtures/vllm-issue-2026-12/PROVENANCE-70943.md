# Where this log came from

- **Source**: https://github.com/vllm-project/vllm/issues/70943 — "[Bug] deepseek-v4-w8a8,
  vllm 0.23.0, 1P1D: 服务接收多模态请求导致服务卡死", opened 2026-12-01. Ascend A3, one
  prefill and one decode instance, four EngineCore DP ranks behind an API server.
- **Verbatim except for one indentation.** The four lines are copied from the issue's `text`
  block exactly — same tags, same pids (671 / 506 / 509 / 510), same timestamps, same 275
  characters per line. The paste indented them by four spaces inside the block; those four
  spaces are removed, because a leading space is not part of what the process wrote and it
  would hide the `(` the tag starts with.
- **Why these four lines**: they are the first good evidence this repository had that
  real reports arrive with a per-process prefix — `(EngineCore_DP0 pid=671) ` — in front of
  *every* line. Before that, a pasted file like this parsed as empty: the env dump's anchored
  rules stopped matching, the engine could not be named from the version line, and the
  watchdog line below produced no fact at all.
- **What it resolves**: `shm.broadcast_stalls 4`, `shm.broadcast_wait_s 60` — four
  processes each reporting one 60 s interval *at the same time*, so the run waited a minute,
  not four. The note under `show` says so.
- **What it cannot say**: it cannot say why no broadcast block came free. The issue's own
  traceback is an `APIServer` `ValueError` for a non-multimodal model handed a multimodal
  request, and the device-side Ascend lines (`notify wait timeout`, `rtsLaunchKernelWithHostArgs`)
  are a second failure of their own; neither is in this excerpt, and neither is a fact about
  the wait. The four lines answer "how long did the ranks wait and how many of them" — not
  "what broke".
