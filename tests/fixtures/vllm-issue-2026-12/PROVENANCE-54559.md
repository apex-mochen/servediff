# Where this log came from

- **Source**: https://github.com/vllm-project/vllm/issues/54559 — a multimodal model served
  with `--enable-expert-parallel` (tags `Worker_TP0_EP0 pid=356`, `Worker_TP1_EP1 pid=408`)
  that hangs after the first request; this capture is the one we replied to
  (issuecomment-6842318355).
- **Verbatim, two lines.** One per worker: `(Worker_TP0_EP0 pid=356)` and
  `(Worker_TP1_EP1 pid=408)`, each `[transformers] Unrecognized keys in `rope_parameters`
  for 'rope_type'='default': {'mrope_section', 'mrope_interleaved'}`.
- **Why these two lines**: the capture prints them six times (two per worker, three rounds of
  loading), and they are the only lines in it about rope at all. When this file was written
  (0.4.123) that message matched no rule, so `audit` called it "worth a look" while `show`
  said nothing about rope — a reader of a hang report could not see that the model's
  mrope keys were dropped.
- **What it resolves**: `rope.ignored_keys mrope_section, mrope_interleaved (rope_type=default)`.
- **What it cannot say**: whether dropping those keys matters for this model. The line is a
  transformers-level warning about the config, not a statement that the server used the
  wrong rope; and it is not the cause of the hang — nothing in this file shows the wait
  itself (that part of #54559 is the py-spy stack, which `show` reads through `_frame_hint`
  in 0.4.121, not through a fact).
