# Every line began with `(EngineCore_DP0 pid=671)` — the run waited a minute, not four

> From the tool: `pip install servediff` — then `servediff show run.log` answers the same question about your log, with line numbers.

A bug report pasted from a 1P1D deployment does not look like a single process's log. It
looks like four interleaved ones, because vLLM's `--prefix` (and `docker compose logs
--prefix`) puts a process tag in front of every line:

```
(EngineCore_DP0 pid=671) INFO 11-30-09:04:55 [patch_shm_broadcast.py:74] No available shared memory broadcast block found in 60 seconds. This typically happens when some processes are hanging or doing some time-consuming work (e.g. compilation, weight/kv cache quantization).
(EngineCore_DP3 pid=506) INFO 11-30-09:04:56 [patch_shm_broadcast.py:74] No available shared memory broadcast block found in 60 seconds. ...
(EngineCore_DP1 pid=509) INFO 11-30-09:04:56 [patch_shm_broadcast.py:74] No available shared memory broadcast block found in 60 seconds. ...
(EngineCore_DP2 pid=510) INFO 11-30-09:04:56 [patch_shm_broadcast.py:74] No available shared memory broadcast block found in 60 seconds. ...
```

Four lines, four pids, two adjacent seconds (`09:04:55`, then three at `09:04:56`). This is
one minute of a hung run reported by four processes that hit the same wall within a second —
which is exactly what a data-parallel group does, the watchdog being armed at slightly
different moments on each rank. Each rank runs the same watchdog and prints every interval
it waited.

## What 0.4.117 printed

```
$ servediff show 70943-prefixed-1p1d-shm-wait.log
shm.broadcast_stalls             4                                                            line 1
shm.broadcast_wait_s             240                                                          line 1

note: this startup waited 240 s (4 min) for a free broadcast block, across 4 interval(s); the sum is a floor, the first wait began before line 1
```

Every word of that is derived from the four lines, and the number is wrong. The runs waited
**at the same time**; adding four concurrent observations gives four minutes for a run that
was stuck for one. "The sum is a floor" was honest about a file with one process in it and
misleading about a file with four — and the tag that says which case this is was sitting
right there at the start of each line, being ignored.

## What it prints now

```
$ servediff show 70943-prefixed-1p1d-shm-wait.log
shm.broadcast_stalls             4                                                            line 1
shm.broadcast_wait_s             60                                                           line 1

note: this startup waited 60 s (1 min) for a free broadcast block, across 4 interval(s); the sum is a floor, the first wait began before line 1
note: the 4 interval(s) come from 4 processes, each printing every interval it waited: they waited at the same time, so the run was stuck for about 60 s, not 240 s
```

`60`, not `240`. The second note is the one that matters: it states the *reason* the number
changed, so a reader who has four ranks in front of them can check it against their own
topology instead of trusting a total. The rule now has the process tag to work with,
because the parser keeps the tag on the side (`Fact.sources`) while the line it reasons over
is the line without it.

An untagged file is untouched: four intervals from one process are still `240 s`, because
one process printing four intervals did sit there for four minutes. The distinction is
carried by the prefix, not guessed from the count.

## The pid in the tag was incidental

The first version read the identity out of `(EngineCore_DP0 pid=671)`, pid included. vLLM
0.34 prints the same tag without it — `(EngineCore_DP0) INFO …` — and the collapse never ran
there: two DP engine cores, one 60 s interval each for the same minute, added up to `120`.

The same two lines, before and after the fix (from
[vllm#71119](https://github.com/vllm-project/vllm/issues/71119), a PP + EPLB + MTP startup
that ends in the 600 s engine-ready timeout):

```text
$ servediff show 71119.log                                    # 0.4.118
shm.broadcast_stalls             2                                                            line 2
shm.broadcast_wait_s             120                                                          line 2

$ servediff show 71119.log                                    # 0.4.119
shm.broadcast_stalls             2                                                            line 2
shm.broadcast_wait_s             60                                                           line 2
note: the 2 interval(s) come from 2 processes, each printing every interval it waited: they
waited at the same time, so the run was stuck for about 60 s, not 120 s
```

What the note needs is *distinct tags*, not distinct pids: the pid says which process, the
name says which role, and both halves of the tag space (`(EngineCore_DP0 pid=671)` and
`(EngineCore_DP0)`) are the same process. The corpus says the widening changed nothing else —
`0 lost, 0 changed, 0 added` over the 74 logs that already existed, and the one value that
moved is this fixture.

The sum was the smaller half of it. `tools/prefix_audit.py` puts the tag in front of every
line of every fixture and reads the corpus twice, and the number it returns for the shape
0.34 prints is the pre-fix number, not a rounding error:

```
$ python tools/prefix_audit.py --tag "(APIServer) " --old ...\sd118\Scripts\python.exe
old  (APIServer)  -> 75 file(s): 38 lose facts, 18 parse empty, 746 keys lost, 0 unreadable
tree (APIServer)  -> 75 file(s): 0 lose facts, 0 parse empty, 0 keys lost, 0 unreadable
```

Thirty-eight files, eighteen of them parsed to *nothing*, because 0.4.118 stripped a tag only
when it carried a pid and 0.34's logger does not. That is the same file set 0.4.117 lost
before any tag handling existed (712 keys then — fewer rules to lose), so between 0.4.117 and
0.4.118 this shape had not moved at all. The pid form, for contrast: `0 lose facts` on both
readers, because that is the one the older fix was written against.

## The tag cost more than one number

Stripping the prefix is not cosmetic. The env dump, the version line, the worker table — the
rules that read them are anchored (`^vLLM Version`, `^env:`, …), because an unanchored
`vLLM Version` inside a traceback or an error message would name the wrong engine. A
four-space paste or a `--prefix` puts a tag where the anchor expects a column, and the rule
stops matching.

Measured on this repository's own corpus, with the tag put in front of every line of every
fixture — the command is in the repository, so the four numbers below are a run, not a
recollection:

```
$ python tools/prefix_audit.py --tag "(APIServer pid=263) " --old ...\sd117\Scripts\python.exe
old  (APIServer pid=263)  -> 75 file(s): 38 lose facts, 18 parse empty, 712 keys lost, 0 unreadable
tree (APIServer pid=263)  -> 75 file(s): 0 lose facts, 0 parse empty, 0 keys lost, 0 unreadable
```

**Eighteen of seventy-five** readable files parsed to *nothing* — not a worse reading, an
empty one. An empty `show` on a log full of facts is the failure mode that makes a tool
look wrong rather than incomplete, and it is the one that a user never reports: they stop
using it instead.

The tag also broke a second path: `engine.version` is read from the version line *and*
from the fact's own evidence text, and the per-worker deduplication reads the rank out of
the same `(Worker_TP7 pid=…)` tag. Both now read the raw line from `sources`, so the rank
survives while the number keeps its `line N`.

## Order matters

The tag is stripped after the ANSI escapes and **before** the bracketed timestamp, because a
line that begins `[2026-11-30 09:04:50]` and a line that begins `(APIServer pid=263) [2026-…]`
would otherwise take two different paths through the parser. Measured when the corpus held
73 fixtures: 71 of them were handled by the tag pass alone; putting it ahead of the timestamp
pass made it 73 of 73. One order is not a preference, it is a count.

## What it does not tell you

It does not tell you *why* no broadcast block came free. That issue's own traceback is an
`APIServer` `ValueError` for a multimodal request sent to a model built without the
multimodal path, and its device-side lines (`notify wait timeout`,
`rtsLaunchKernelWithHostArgs`) are a second failure on Ascend hardware. Neither is in this
excerpt, and neither is a fact about the wait — the four lines answer "how long, and how
many of them", not "what broke".

It also cannot see the topology. Four tags are four processes; whether those four share one
broadcast buffer is the model's structure, printed elsewhere. The note says the waits were
concurrent because the tags differ and the lines print within the same second, and stops
there.

## Where to look next

- `servediff show run.log` on your own paste: if `shm.broadcast_wait_s` is a multiple of
  the watchdog interval, compare it with `shm.broadcast_stalls` before believing the total —
  a stuck DP group reports one interval per rank, not one per minute.
- `servediff audit run.log` is the check for the empty-parse failure: it lists every line no
  rule read. A file that prints `0 unread line(s)` and still shows nothing is a bug worth
  reporting; a file with forty unread lines is a paste that needs its tag.
- `servediff diff hung.log healthy.log` puts the stalls and the wait side by side, so
  "the healthy run never printed it" is a row.

The fixture is `tests/fixtures/vllm-issue-2026-12/70943-prefixed-1p1d-shm-wait.log`, copied
from [vllm#70943](https://github.com/vllm-project/vllm/issues/70943) with one change — the
four spaces the paste added inside its code block are removed — and its provenance file
next to it says what is missing and why that matters.
