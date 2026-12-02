# Where this log came from

- **Source**: https://github.com/vllm-project/vllm/issues/49101 — a run whose engine died at
  KV-cache init and whose shutdown filled the paste with TCPStore failures.
- **Verbatim, four lines**: `(EngineCore pid=9844) ERROR … Worker proc VllmWorker-2 died
  unexpectedly, shutting down executor.`, then `[rank3]:[W719 14:32:42.606283671 TCPStore.cpp:125]
  [c10d] recvValue failed on SocketImpl(fd=78, addr=[localhost]:39598, remote=[localhost]:42967):
  Connection reset by peer`, then `Exception raised from recvBytes at
  /pytorch/torch/csrc/distributed/c10d/Utils.hpp:679 (most recent call first):` and one frame.
- **Why these**: the C++ exception header introduces a native stack whose frames are noise;
  without a rule it was itself a finding. The `recvValue failed` line is real — but as a fact
  it is "the store lost a peer", and the socket numbers in it change every run.
- **What it resolves**: `startup failed`, `dist.store_error recvValue: Connection reset by
  peer`.
- **What it cannot say**: that the store failure caused the run to fall over. In this paste it
  is the last minute of a process that had already decided to shut down.
