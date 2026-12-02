# The environment dump is a log too

> From the tool: `pip install servediff` — then `servediff show run.log` answers the same question about your log, with line numbers.

When a server misbehaves, people paste the output of `collect_env.py` into the issue. It reads like
a wall of versions — but it is the same kind of object as any other startup log: a handful of
numbered lines, each one a statement about what the process could see. `servediff show` reads it
that way, and `diff` compares two of them the way it compares two startup logs.

```text
$ servediff show sglang-0.5.20-env-dump.log
engine                           sglang                                                       line 9
engine.version                   0.5.20                                                       line 9
env.cuda_driver                  580.126.09                                                   line 7
env.lib.flashinfer_cubin         Module Not Found                                             line 12
env.lib.flashinfer_jit_cache     Module Not Found                                             line 13
env.pip.flashinfer-python        0.6.18                                                       line 11
env.pip.sglang-kernel            0.4.7                                                        line 10
env.pip.transformers             5.12.1                                                       line 15
```

Every row says which line it came from, including the row that says which engine this is. An env
dump never prints `server_args=`, so for a long time these dumps came out with no `engine` row at
all — and a diff against a log that did carry one reported `engine` as a fact one side was missing.
Now `sglang: 0.5.20` and `vLLM Version : 0.32.0` count as the engine naming itself.

## Two dumps, twenty-three differences

The interesting case is not one dump. It is two — the run that worked and the run that did not:

```text
$ servediff diff vllm-0.30.0-gvisor-cuda-collectenv.log vllm-0.32.0-cuda-collectenv.log
note: versions differ: 0.30.0 vs 0.32.0: a fact that appears on one side only may be a line this
release started or stopped printing, not a setting you changed

fact                             baseline                                 candidate                                status
engine.version                   0.30.0                                   0.32.0                                   changed
env.os                           Debian GNU/Linux 12 (bookworm) (x86_64)   Ubuntu 24.04.3 LTS (x86_64)              changed
env.pip.flashinfer-python        0.6.18.post1                              0.7.0.post1                              changed
env.pip.numpy                    2.3.5                                     2.2.6                                    changed
env.pip.torch                    2.13.0                                    2.13.0+cu130                             changed
env.python                       3.12.14                                   3.12.3                                   changed
env.var.NVIDIA_DRIVER_CAPABILITIES all                                       compute,utility                          changed
env.var.CUDA_VERSION             <absent>                                  13.0.2                                   only_candidate
env.var.TORCH_CUDA_ARCH_LIST     <absent>                                  7.5 8.0 8.6 8.9 9.0 10.0 12.0           only_candidate
gpu.model                        NVIDIA L4                                 <absent>                                 only_baseline
23 difference(s); 6 fact(s) identical. Absent means the log did not print it, not that it was off.
```

Twenty-three differences is not a finding; it is a reading list. Most of them are the base image: a
different distro, a different driver, a Dockerfile that exports `CUDA_VERSION` and
`TORCH_CUDA_ARCH_LIST` and the older one does not. Two of them are worth a second look:

- `env.pip.torch 2.13.0` against `2.13.0+cu130`. Same version number, different wheel. A pin that
  says `torch==2.13.0` installs either one depending on the index it resolves against, so "we run
  the same versions" can be true in `requirements.txt` and false in the process.
- `env.pip.flashinfer-python 0.6.18.post1` against `0.7.0.post1`, with
  `env.var.TORCH_CUDA_ARCH_LIST` present only on the newer side. The kernels compiled for a list of
  architectures are not the kernels compiled for the card in the box.

The tool does not decide which of the twenty-three matter. It puts a line number on every one of
them and says which side never printed it, which is what makes the reading list short instead of
infinite.

## A dump of one engine against a dump of the other

SGLang dumps and vLLM dumps land in the same issue tracker and the file names look alike, so
sooner or later someone diffs one against the other without meaning to. `diff` now says so before
the table:

```text
$ servediff diff sglang-0.5.20-env-dump.log vllm-0.32.0-cuda-collectenv.log
note: comparing sglang with vllm; only shared facts line up
```

and `engine` is an ordinary row in that table (`sglang` against `vllm`, `changed`), not an
assumption the reader has to make from the title of the issue.

## What an env dump cannot tell you

- Values are what the variables were set to when the dump ran. `VLLM_USE_FLASHINFER_SAMPLER=0` in
  the shell says nothing about which sampler the engine used after its own checks.
- `<absent>` means the line was not printed. On a run that used a different entry point it usually
  means the variable was never exported, not that the feature was off.
- Package versions do not predict throughput. The dump narrows the search; it does not answer the
  performance question — that needs an A/B run.

Reproduce any of this with the fixtures in the repository:

```text
servediff show tests/fixtures/sglang-0.5.20-env-dump.log
servediff diff tests/fixtures/vllm-0.30.0-gvisor-cuda-collectenv.log tests/fixtures/vllm-0.32.0-cuda-collectenv.log
servediff diff tests/fixtures/sglang-0.5.20-env-dump.log tests/fixtures/vllm-0.32.0-cuda-collectenv.log
```
