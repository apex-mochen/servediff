# Where this log came from

- **Source**: https://github.com/vllm-project/vllm/issues/55114 — a disaggregated prefill/decode
  pair whose prefill workers could not register with the Mooncake bootstrap server.
- **Verbatim, three lines** (lines 11–13 of the paste):
  `ERROR 07:57:23.572 [mooncake_connector.py:1600] Error registering engine_id='<engine-id>'
  dp_rank=0 tp_rank=1 pp_rank=1 addr='tcp://<worker-ip>:<port>' with bootstrap server:` and two
  more with `pp_rank=0` and `tp_rank=0 pp_rank=1`.
- **Why these**: the reporter pasted the header lines only, so the reason after the colon is
  absent from the paste. What the lines do say — which ranks never joined — was unreadable before
  0.4.128.
- **What it resolves**: `transfer.register_error` (`dp 0 tp 1 pp 1`, `dp 0 tp 1 pp 0`,
  `dp 0 tp 0 pp 1`).
- **What it cannot say**: why the registration failed. The line ends at a colon; a detail
  message on the next line, if the paste had included it, would be a different fact.
