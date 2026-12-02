# Seventy real startup pastes, and the three things `audit` was still getting wrong

> From the tool: `pip install servediff` — `servediff audit run.log` lists the lines it could not read, before you trust any `diff`.

`servediff audit` has one job: split a log nobody wrote rules for into **noise** (route tables,
banners, progress bars, tracebacks) and **shapes worth a look** (lines that look like a setting
and no rule reads). Get that split wrong in either direction and the tool is useless exactly
when someone needs it — a startup that broke.

Most of the shapes the corpus already covers came from full logs shipped with the repo. The
question this exercise asked was different: **what does the audit say about the logs people
actually paste into issues?** Not curated captures — whatever was inside a fenced code block
when a stranger reported a hang.

## The sample

Seventy log-shaped blocks extracted from the bodies of 72 open `vllm` issues that mention
`shared memory broadcast block`. Selection was mechanical: every fenced block that carried a
timestamped log line, pasted as-is. Some are one line, some are hundreds.

Run against the tree at `0.4.122`:

```text
70 blocks   1 077 lines worth a look   2 401 lines classified noise   351 distinct shapes
```

That is the honest starting point: for every four lines the tool asked a reader to look at, it
was right about one.

## What was in the 1 077

Sorting the shapes by how many blocks carried them, the list fell into five groups, and only
one of them was a settings gap:

| group | example |
|---|---|
| one-off failures in exotic stacks | `DeepEP timeout check failed`, `notify wait timeout`, HCCL `ALLGATHER` failure, `custom_all_reduce.cuh 'invalid argument'` |
| work in progress | flashinfer `[Autotuner]` begin/end, triton `gemm` tuning bar, `Compile and warming up model for size 1024`, TileLang `begins/completes to compile` |
| tracebacks, *if* the paste was collected by a container runtime | `2026-08-05T18:07:02.262698603Z … Traceback (most recent call last):` (286 lines) |
| deprecations and notices | transformers `use_fast`, `FutureWarning` from `<frozen importlib…>`, HF Hub rate-limit notice, `...<42 lines>...` (34 lines) |
| real settings | `Setting kv cache block size to 64 for DEEPSEEK_V32_INDEXER backend`, `Unrecognized keys in rope_parameters …` (24 lines) |

Failures are covered elsewhere — `startup.error` carries the root cause, and the notes say
which process died first. Progress is progress: it names a kernel, never a setting. The last
two rows are the interesting ones, because both were *the tool's* fault.

## Fix one: a timestamp the stripper half-consumed

vLLM prints `INFO 10-28 11:26:34` — month-day, no year. A capture collected by a container
runtime instead starts `2026-08-05T18:07:02.262698603Z`. The prefix stripper knew the first
form and consumed exactly three fraction digits of the second, leaving `698603Z` glued to the
message — after which `Traceback (most recent call last):` and its `File "…"` frames no longer
matched the noise list. One prefix, one character class, 286 lines: **27 % of everything the
audit was asking readers to look at**, and every one of them a stack frame.

The fix is a wider fraction (`\d{1,9}`) and an optional trailing `Z`, in the one prefix
pattern everything else builds on. On the smallest verbatim fixture of it — vllm#51297, eight
lines with the failure, the frames and the watchdog:

```text
$ servediff audit 51297-rfc3339-prefixed-traceback.log        # 0.4.123
5 unread line(s), 5 shape(s)
  2 line(s) worth a look — no rule reads them …
     1  N-N-NTN:N:N.NZ (Worker_TPN pid=N) ERROR … [multiproc_executor.py:N] Traceback (most recent call last):
     1  N-N-NTN:N:N.NZ (Worker_TPN pid=N) ERROR … [multiproc_executor.py:N]   File "/mnt/env/deepthought/…

$ servediff audit 51297-rfc3339-prefixed-traceback.log        # 0.4.124
5 unread line(s), 5 shape(s)
  nothing worth a look: every unread line is noise.
```

The facts from that same file do not change: `startup failed`,
`startup.error WorkerProc hit an exception (see worker stack)`, `shm.broadcast_wait_s 60`.

## Fix two: four notices that are not settings

Same sweep, 34 lines: a paste's own elision (`...<42 lines>...` is the reporter saying "more of
the same"), HF Hub's unauthenticated-request notice, `FutureWarning` printed from
`<frozen importlib._bootstrap_external>`, and transformers deprecating an argument
(`The ``use_fast`` parameter is deprecated and will be removed …`). Each is narrow enough that
a real setting cannot match it — that is the rule this file's noise list is built on: a
pattern that *could* swallow a configuration line is a missed fact wearing a clean report.

## Fix three: two settings the audit was pointing at, unread

The remaining 24 lines were two settings, and the audit was right to flag them.

`Setting kv cache block size to 64 for DEEPSEEK_V32_INDEXER backend` (vllm#47934, 4×TP GLM
MoE-DSA): a per-backend block size, which is **not** the attention page size — so two runs can
agree on `kv_cache.tokens`, `kv_cache.dtype` and `kv_cache.layout` while the page the sparse
indexer reads differs. Two such runs used to diff as identical.

`[transformers] Unrecognized keys in rope_parameters … {'mrope_section', 'mrope_interleaved'}`
(vllm#54559): the model config asked for rope keys this transformers build dropped, and it was
the only rope line in that hang report — a line that changes what the model does, filed as
warning text.

Both are facts now, with glossary entries that state the trap (a block-size change moves memory
and latency together; dropped rope keys are a behaviour change, not a verbose warning).

## Where it landed

| | 0.4.122 | 0.4.123 | 0.4.124 | 0.4.125 |
|---|---|---|---|---|
| lines worth a look | 1 077 | 1 053 | 753 | **623** |
| distinct shapes | 351 | — | 284 | **252** |
| lines classified noise | 2 401 | 2 401 | 2 701 | 2 810 |

The remaining 623 are what the sample really contains. A keyword sweep over them — not a claim
about correctness, just a first sort — puts 270 in failure lines, 93 in progress bars and the
rest in neither bucket. That number is the useful one: it is the size of the queue, measured on
the logs people actually paste, instead of guessed.

0.4.125 took the next 130 off it, both classes the sweep named: 104 were a crash dump's native
`frame #N:` backtrace (vllm#49101 — the facts live in the error line above the stack), and 26
were settings vLLM prints when KV leaves the card or a wheel disables a kernel path
(vllm#46933, #55114, #45447): `transfer.connector OffloadingConnector`,
`transfer.offloading_spec CPUOffloadingSpec`, `transfer.use_mla True`,
`kernel.triton_disabled no CPU backend in this build`.

Reproduce it: any corpus of pastes works, since the audit reads text and nothing else. The
split is `audit.unread_samples()` then `audit.split()` — note that `unread()` alone returns
*all* unread lines, noise included, which is how I first reported 2 101 for a set that was
1 077 worth-a-look. The measurement caught that too.
