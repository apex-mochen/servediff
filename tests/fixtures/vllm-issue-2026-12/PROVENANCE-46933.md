# Where this log came from

- **Source**: https://github.com/vllm-project/vllm/issues/46933 — a two-worker run with KV
  offloading on (vLLM 0.34-era `factory.py`), pasted as a fenced block of startup lines.
- **Verbatim, two lines.** `(Worker_TP0 pid=4135343) INFO 06-27 19:49:56 [factory.py:61] Creating
  offloading spec with name: CPUOffloadingSpec`, then the same worker at `factory.py:62`
  `Creating v1 connector with name: OffloadingConnector and engine_id: 213472be-…`.
- **Why these two**: KV offloading changes where a token's cache lives, so two runs can agree on
  `kv_cache.tokens`, `kv_cache.dtype` and `kv_cache.layout` and still differ in memory and
  latency. Neither line matched a rule before 0.4.125, so `audit` listed them under "worth a
  look" and a diff of an offloaded run against a resident one read as identical on the cache.
- **What it resolves**: `transfer.connector OffloadingConnector`,
  `transfer.offloading_spec CPUOffloadingSpec`.
- **What it cannot say**: how much was moved to host memory. That is only in the memory split
  (`kv_cache.committed_gib` and `gpu.consumed_gib`), and the spec's class name says nothing
  about the size.
