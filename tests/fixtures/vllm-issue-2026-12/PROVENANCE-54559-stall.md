# Where this log came from

- **Source**: https://github.com/vllm-project/vllm/issues/54559 — the full startup capture for the
  TP=2 + expert-parallel run whose shared-memory broadcast never got a block. This is the paste
  the repo's diagnostic comment replied to (issuecomment-6842318355), and the one that exposed
  the note bug fixed in 0.4.131.
- **Verbatim, 102 lines**, one file, no elision. The only change is line endings: the paste
  arrived with CRLF (it was copied on Windows) and this file is LF like every other fixture.
- **What it resolves**, in the order a reader meets it:
  - a burst of 39 `memory allocation failed with OOM on device 0 while trying to allocate
    20971520 bytes` lines inside 2.3 s (11:33:26.640 → 11:33:28.959), 9.19 MiB free of 79.14 GiB
    — `torch.oom_device`, `torch.oom_free_mib`, `torch.oom_requested_mib`, `torch.oom_total_gib`;
  - the PLE-offload worker's three markers one second later (11:33:31): registrations for
    `dp_size=1, tp_size=2`, `Busy-loop started.`, `Worker ready - 1 PleOffloadLayer(s)` —
    `ple.registration`, `ple.busy_loop`, `ple.ready`;
  - 16 identical `shm_broadcast.py:801` waits at an exact 60 s cadence, 11:34:32 → 11:50:31 —
    `shm.broadcast_stalls 16`, `shm.broadcast_wait_s 960`, with `repeats` placing the first
    wait at 11:33:32;
  - the KV sizing line the note used to call the end of the file (line 89):
    `--kv-cache-memory=6569298637` — `kv_cache.suggested_bytes` / `kv_cache.suggested_gib`.
- **Why it is in the corpus**: the corpus had two excerpts of this issue (two rope lines and four
  registration lines) and not the capture itself, so the note that said "stops at line 89" about a
  102-line file could not have been caught here. It can now: `note lines fit the file` is
  invariant 13, and this file is the case it is written against.
- **What it cannot say**: which process held the shared memory, or whether `/dev/shm` was full.
  The capture has no `df -h /dev/shm`, no py-spy stack, and no `ready` line — the engine never
  reported one. The OOM burst is 5 s before the first wait, not inside it, so "the OOM caused the
  hang" is a hypothesis the file supports and does not prove.
