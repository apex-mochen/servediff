# Where this log came from

- **Source**: https://github.com/vllm-project/vllm/issues/48809 — a TP=4 run of an MoE model
  whose startup is dominated by TileLang compiling three fused kernels, pasted as a fenced
  block.
- **Verbatim, six lines** (TP0's copies of three pairs): `TileLang begins to compile kernel
  \`mhc_pre_big_fuse_with_norm_tilelang\` with \`out_idx=None\`` at 16:03:24, its
  `TileLang completes to compile kernel …` at 16:03:34, then `mhc_post_tilelang` at 16:03:48
  and `hc_head_fuse_tilelang` at 16:04:20, each with its completion line. Every other rank
  prints the same six.
- **Why these**: a kernel that is compiled rather than loaded is startup seconds; the same box
  on its second run lists none of them. Before 0.4.126 all of it was "worth a look", so a paste
  that was entirely a cold compile cache read as thirty unknown lines across four ranks.
- **What it resolves**: `kernel.tilelang_jit` with one value per kernel name.
- **What it cannot say**: how long each compile took. The begin/complete pair carries the
  timestamps, but a duration is not a setting and two runs differ in it.
