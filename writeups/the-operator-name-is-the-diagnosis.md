# The collective timed out; the device was inside a quant kernel

> From the tool: `pip install servediff` — then `servediff show run.log` answers the same question about your log, with line numbers.

An Ascend 910B run of a DeepSeek-family model stopped producing tokens.
[vllm#70943](https://github.com/vllm-project/vllm/issues/70943) has the paste: a wall of
`torch_npu` warnings, four of them saying this:

```text
W1130 09:04:50.590514  1468 ../torch_npu/csrc/distributed/ProcessGroupHCCL.cpp:982]
  Process group work ALLGATHER, seq_num 3585936 dispatch timeout. device 3:
  the current working operator name is aclnnDynamicQuantV2.
W1130 09:04:50.590523  1468 ... Process group work ALLTOALL_BASE, seq_num 3585937 ...
W1130 09:04:50.590530  1468 ... Process group work REDUCE_SCATTER, seq_num 3585938 ...
W1130 09:04:50.590537  1468 ... Process group work ALLGATHER, seq_num 3585939 ...
```

Read as four warnings, this paste says "collectives are timing out" — true, and it describes
every multi-node hang that ever was. Read as a sequence, it says something sharper: **four
different collectives give up within 23 microseconds of each other, on device 3, and all four
name the same operator.** All-gather, all-to-all, reduce-scatter and a second all-gather cannot
individually be slow while one quant kernel is the thing the device is inside. What timed out is
the *dispatch*: the collective never got into the stream at all. The link was not the problem,
the launch order was.

Until 0.4.127 every line of that shape was "worth a look" in `servediff audit` — 28 of them
across the 70 real pastes in the survey, all unreadable, all asking a reader to notice by eye
that the operator field repeats. It is one fact now:

```text
$ servediff show 70943-hccl-dispatch-timeout.log --json
  "hccl.dispatch_timeout": {
    "value": [
      "ALLGATHER seq_num 3585936 on device 3 (inside aclnnDynamicQuantV2)",
      "ALLTOALL_BASE seq_num 3585937 on device 3 (inside aclnnDynamicQuantV2)",
      "REDUCE_SCATTER seq_num 3585938 on device 3 (inside aclnnDynamicQuantV2)",
      "ALLGATHER seq_num 3585939 on device 3 (inside aclnnDynamicQuantV2)"
    ],
    "evidence": [[1, "W1130 09:04:50.590514  1468 … Process group work ALLGATHER, seq_num 3585936 …"], …]
  }
```

Which is the whole point of reading a log into facts rather than grepping it: the repeated field
is now a column. Two pastes from the same box before and after a change stop being "the hang
looked the same" and become "same four collectives, same device, a different operator".

`seq_num` is kept because it orders the four events; it is dropped from time comparisons, because
it counts from process start and is not a clock. The timestamps (`09:04:50.590514` → `.590537`)
are dropped for the same reason `same-box-twice` drops durations: they move between runs of the
same build.

The same reading applies to the NVIDIA-side counterpart in
[vllm#46509](https://github.com/vllm-project/vllm/issues/46509), where a wide-EP prefill pod
never produced a first token:

```text
$ servediff show 46509-deepep-timeout.log --json
  "moe.deepep_timeout": {
    "value": [
      "rank 7 thread 0 (value 1024)", "rank 7 thread 1 (value 0)",
      "rank 7 thread 2 (value 0)", "rank 7 thread 3 (value 0)"
    ]
  }
```

DeepEP's own watchdog fires per rank and per stream. Four streams on rank 7, one of them parked
on a non-zero counter — that is a different shape from "every rank waiting", which is what a
paste looks like when the peer never arrived at all.

## What this does not claim

`dispatch timeout` is the framework's word for "I gave up waiting to launch", not a diagnosis of
why. Both facts record that the wait happened, on which ranks/streams/devices, and what the device
was doing at that instant. They do not say which rank started the wait first — the HCCL lines
carry no rank, and DeepEP's line carries one rank because only one rank printed.

## The numbers behind this tranche

Same 70 pastes, same counting method (`audit` worth-a-look, not the older `unread()`):

```text
0.4.126   524 worth-a-look   2 867 noise   228 shapes
0.4.127   402 worth-a-look   2 911 noise   214 shapes
```

Five facts (these two plus `kernel.cuda_error` for custom all-reduce failures, `dist.store_error`
for NCCL's store probe, and `kernel.flashinfer_autotune`'s bucket set) and four blocks of warmup
progress turned back into noise — `[AutoTuner]: Tuning … N%|`, `Autotuning process ends`,
`Compile and warming up model for size N`, `Warming up DeepSeek V4 sparse MLA attention for
mixed tokens=N`.
