# Where this log came from

- **Source**: https://github.com/vllm-project/vllm/issues/71142 — "[Bug]: Qwen3.8-27B NVFP4 MTP3
  final KV admission fails at 36k on RTX 5090", opened 2026-12-01 against
  `vllm/vllm-openai:cu135-nightly-de7cf7f8cb5dc47d2e65207e0fabbe2c8f0d73b3` (vLLM
  `0.34.1rc1.dev254+gde7cf7f8c`), one RTX 5090, `--max-model-len 36000 --max-num-seqs 1
  --gpu-memory-utilization 0.85 --speculative-config.method mtp`.
- **Not verbatim, and cut on purpose.** The issue's block is the EngineCore traceback through
  `finalize_extensible_kv_cache` → `shrink_kv_cache_configs` → `_check_enough_kv_cache_memory`,
  ending in the `ValueError`. This fixture keeps only the `ValueError` line, because the frame lines
  are a Python stack rather than server output and every one of them would be a line a rule has to
  read. The message itself is copied whole, including the trailing advice: one physical line,
  exactly as the server printed it.
- **Why it is here**: it is the commonest vLLM startup failure that is not an OOM — the KV cache
  does not fit the request the operator asked for, and the log already carries both sides of the
  comparison plus the length it *would* support. No earlier fixture has this message, so the three
  rules that read it (`kv_cache.needed_gib`, `kv_cache.available_gib`, `model.max_len_fit`) had
  never fired on a real log.
- **What it resolves**: `kv_cache.needed_gib 3.35`, `kv_cache.available_gib 3.18`,
  `model.max_len_fit 34112`, and `startup failed` with the message kept on one line. The gap is
  0.17 GiB, and the estimate says the same card could serve 34 112 tokens instead of 36 000.
- **What it cannot say**: it does not say *what* took the 0.17 GiB. The reporter's own finding —
  the vision encoder's `pos_embeds` staying referenced through the remaining vision blocks — is a
  change outside the log; the log only sizes the hole. It also cannot say whether a later retry
  with a smaller `max_model_len` succeeded, because the excerpt has no later lines.
