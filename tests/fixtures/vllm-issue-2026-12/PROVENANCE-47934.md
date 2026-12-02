# Where this log came from

- **Source**: https://github.com/vllm-project/vllm/issues/47934 — a GLM-5.2 FP4 MoE-DSA
  deployment (architecture `GlmMoeDsaForCausalLM`, 4×TP, V2 model runner, engine
  `0.23.1rc1.dev861+gcbe9c40f9`), pasted as a full startup capture.
- **Verbatim, four lines.** The same sentence from the four workers: `(Worker_TP0 pid=14974)`,
  `TP1 pid=14975`, `TP2 pid=14976`, `TP3 pid=14977`. Each carries an identical
  `[interface.py:620] Setting kv cache block size to 64 for DEEPSEEK_V32_INDEXER backend.`
- **Why these four lines**: they are the only row in that capture that says anything about the
  indexer cache. Before 0.4.123 the line matched no rule, so `audit` listed it under
  "worth a look", and a diff of two runs agreed on `kv_cache.tokens` / `kv_cache.dtype` /
  `kv_cache.layout` while a backend block size differed without a row.
- **What it resolves**: `kv_cache.backend_block_size 64 (DEEPSEEK_V32_INDEXER backend)`,
  once (the four workers print one value; `servediff` keeps the line, not four rows).
- **What it cannot say**: the attention page size is a different number and is not in this
  file. Nor does the line say why 64 was chosen — it is the value the engine picked, not a
  setting the reporter passed.
