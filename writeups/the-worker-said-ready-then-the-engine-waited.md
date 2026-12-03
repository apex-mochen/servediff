# The worker said ready, then the engine waited 959 seconds

A hung vLLM startup has one voice: the engine's watchdog.

```
(EngineCore pid=260) INFO 08-31 11:34:32 shm_broadcast.py:801] No available shared memory
broadcast block found in 60 seconds. This typically happens when some processes are hanging
or doing some time-consuming work (e.g. compilation, weight/kv cache quantization).
```

It repeats every minute and says nothing about who is hanging. The guess it invites — "still
compiling" — is in the sentence, so people go looking for a compile that is slow, and this
file rules that out. The paste is vLLM issue #54559, 102 lines, TP/EP with PLE offload, a
startup that never printed ready.

## Three lines the watchdog never prints

The engine's watchdog is written by `EngineCore`. The offload worker is a different process
(`PleOffloadWorker pid=616`), and it reported itself twice, plus once by the TP worker that
received the registration:

```
49  (PleOffloadWorker pid=616) 11:33:31 worker.py:576] Registrations complete (dp_size=1, tp_size=2, layers=[...ple_embedding]).
50  (PleOffloadWorker pid=616) 11:33:31 worker.py:590] Busy-loop started.
51  (Worker_TP0_EP0 pid=356)    11:33:31 worker.py:232] Worker ready - 1 PleOffloadLayer(s): [...ple_embedding]
```

`servediff show` reads those as three facts (`ple.registration` = `dp 1, tp 2`, `ple.busy_loop`
= `started`, `ple.ready` = `1 layer(s)`), because "the worker came up" and "the engine can
reach the worker" are two different claims and only one of them was being printed.

The worker's half of the claim is true: it registered both GPU workers (lines 46 and 48,
11:33:29 and 11:33:30), finished registrations, and entered its busy loop at 11:33:31.

## The subtraction that dates the first wait

A watchdog line is stamped at the **end** of its wait, not the start. So the first one, at
11:34:32, began at 11:33:32:

```
ready (line 51)        11:33:31
first wait begins      11:33:32   <- 1 s later
first wait ends        11:34:32   (line 68)
last wait ends         11:50:31   (line 102)
```

That is 1 second, not "some time-consuming work". The engine asked for a broadcast block
almost immediately after every participant had declared itself ready, and the first block
request already failed.

## The file also contains the counter-proof

CUDA graph capture finished, successfully, in the middle of the stall:

```
86  (Worker_TP0_EP0 pid=356) 11:37:55 Graph capturing finished in 85 secs, took 3.26 GiB
87  ... Free memory on device (78.46/79.14 GiB) ... Current kv cache memory in use is 9.45 GiB
90  (EngineCore pid=260) 11:38:30 No available shared memory broadcast block found in 60 seconds.
```

Capture ended at 11:37:55. The watchdog fired again at 11:38:30 and kept firing to 11:50:31 —
thirteen more minutes, sixteen waits in total (span 959 s, every gap exactly 60.000 s). So
"compilation is still running" cannot be the reason: the compile finished, and the engine's
block requests kept timing out.

What the file supports is narrower and more useful than a theory: at every point where the
log could be checked, *every* process had declared ready or finished its work, and the
engine's writer still found no block. The reader side never drained one.

## What this paste cannot say

It has no `df -h /dev/shm`, no py-spy stacks, and it ends at 11:50:31 in the middle of a
stall. So the honest conclusion is a ranked question, not a diagnosis: is `/dev/shm` full
(which a size check answers in one line), or is a reader stuck (which a stack on pid 260,
356, 408 and 616 answers)? Both checks are cheap, and both were missing from the thread for
three weeks.

The 39-line OOM burst above this section (20 MiB requested against 9.19 MiB free, 2.32 s,
11:33:26.640 → 11:33:28.959) is five seconds before the first wait begins. It is a plausible
pressure source and not a demonstrated cause: the allocator recovered, all workers came up
after it, and nothing in the file connects the two events except their order.

## The rule this produced

`servediff` now reads the offload worker's own three lines as facts, so the next paste of
this shape answers "did the worker come up" without anyone asking for a stack first. The
capture itself is in the corpus (`tests/fixtures/vllm-issue-2026-12/54559-stall-after-oom-burst.log`,
102 lines verbatim), which is what makes the three facts testable rather than asserted.

```
servediff show 54559-stall-after-oom-burst.log
servediff audit --max-shapes 0 54559-stall-after-oom-burst.log   # 0 shapes worth a look
```
