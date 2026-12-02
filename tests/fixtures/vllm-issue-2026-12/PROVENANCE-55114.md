# Where this log came from

- **Source**: https://github.com/vllm-project/vllm/issues/55114 — a Mooncake-connector
  deployment (disaggregated prefill/decode over a KV transfer backend), pasted as a fenced
  block of connector lines.
- **Verbatim, two lines.** `INFO 07:57:18.547 [mooncake_connector.py:2333] Registering KV_Caches.
  use_mla: True` and a later one at `07:57:18.831` (the connector prints it per registration).
- **Why these two**: this is the only line in a Mooncake run that names the KV format being
  registered. An MLA model with `use_mla: False` does not fail here — it registers the wrong
  shape — and a reader cannot see that from the flags. Before 0.4.125 the line was unread and
  `show` said nothing about KV transfer at all.
- **What it resolves**: `transfer.use_mla True`.
- **What it cannot say**: whether the receiving side agrees. That is in the peer's own log, not
  this one.
