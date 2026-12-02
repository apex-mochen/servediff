# Where this log came from

- **Source**: https://github.com/vllm-project/vllm/issues/47934 — a run on the V2 model runner
  whose server warns that a request parameter it accepted does nothing.
- **Verbatim, one line** (line 23 of the paste): `(APIServer pid=14172) WARNING 07-08 00:02:05
  [vllm.py:2149] Model Runner V2 does not yet support the thinking_token_budget request
  parameter. Set VLLM_USE_V2_MODEL_RUNNER=0 if this is required.` The same warning appears again
  from a worker (line 110).
- **Why these**: it is the only line that says a client-supplied budget is being dropped, and the
  0.4.128 rule turns it into `thinking_token_budget (Model Runner V2 ignores it)` so two runs on
  different runners are comparable by what each honours.
- **What it resolves**: `serving.ignored_param`.
- **What it cannot say**: whether any request in that run actually sent the parameter. The
  warning is printed once at startup, whether or not a client ever sets it.
