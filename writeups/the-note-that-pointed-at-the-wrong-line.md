# The note that pointed at a line the file passes through

A reader asking "why did my startup stop" has two things to go on: the last line the file
printed, and whether anything after it says "ready". When the second is missing, `servediff`
adds a note saying where the file ends, because a truncated paste and a hung server look the
same otherwise.

Last week that note was wrong in a way I only found by reading a paste twice. Here is the
paste: vLLM issue #54559, 102 lines, a TP/EP startup that never got to ready.

## What it said

```
note: the log stops after CUDA graph capture at line 89: no line for server ready — a startup
that ends here says nothing about what came after it
```

And here is line 89:

```
(Worker_TP1_EP1 pid=408) INFO 08-31 11:37:55 gpu_worker.py:919] Free memory on device
(78.46/79.14 GiB) on startup. Desired GPU memory utilization is (0.95, 75.18 GiB). Actual usage
is 64.39 GiB ... Replace gpu_memory_utilization config with `--kv-cache-memory=6569298637`
(6.12 GiB) to fit into requested memory ...
```

That is a memory-sizing line, not an ending. Lines 90 through 102 are the same broadcast
warning, thirteen more times, the last one stamped 11:50:31:

```
(EngineCore pid=260) INFO 08-31 11:50:31 shm_broadcast.py:801] No available shared memory
broadcast block found in 60 seconds. ...
```

So the sentence "the log stops after CUDA graph capture at line 89" was true about the stage
and false about the place. Capture itself did happen — lines 83 to 86 carry `PIECEWISE x51`,
`FULL x35`, 85 s and 3.26 GiB — but a reader who went to line 89 to see the end found a
suggestion about KV-cache flags, and a reader who trusted the sentence would conclude the file
ended there and stop asking for the missing lines.

## Where the number came from

The note is built from `last`: the highest line any fact cites. On this paste that is line 89,
because it is where the second `--kv-cache-memory` suggestion sits, and it was appended to a
sentence about "stops" without a denominator. Nothing in the sentence was invented; the
precision was borrowed from a number that measured something else. That is the same failure as
an invented fact, one abstraction down: the value is real, the claim about it is not.

## What it says now

```
note: the log stops after CUDA graph capture at line 89 of 102 (the 13 line(s) after it carry
no fact): no line for server ready — a startup that ends here says nothing about what came
after it
```

Three things changed:

- the file's own length is in the sentence, so "89" is a position in a file rather than an end;
- the gap is named, and "carry no fact" is true by construction — `last` is the maximum line
  any fact cites, so no line after it can appear in the table;
- when a file really does end on its last fact, the wording is untouched. There is no gap to
  name, and "of 19" to someone looking at a 19-line file is noise dressed as precision.

## It was not one paste

Checked over the 98-log corpus before the change: four notes named a line, and **three of them
pointed at a line with more lines after it** — gaps of 1, 5 and 1. The biggest case is this
one, and it is not in the corpus: it is a real paste from an issue, which is exactly where the
corpus is weakest. So the regression test cuts a fixture down instead:
`a2-stuck-on-shm-broadcast.log` ends on five repeats, and its 19-line copy has to keep the
plain wording.

## Then the class, not the instance

Fixing this paste would have left the next one to be found by luck again, so the shape is now
check 13 of 13 in `tools/invariants.py`. `claim_problem(note, real_lines)` says: a note may
cite only lines the file has, and a "stops after" note with a gap has to admit it. The check
takes strings, not versions, which is how it can be shown failing:

```
0.4.130's sentence, 102 lines  -> ('13 line(s) after it and the note does not say so', 102)
0.4.131's sentence, 102 lines  -> None
"at line 300" in a 102-line file -> ('cites line 300 in a 102-line file', 300)
```

Its first version flagged the note `a worker died at line 2, before the first wait at line 8`,
which claims no ending at all; the rule was narrowed to "every cited line must exist" plus
"this family must disclose its gap", and the corpus went back to 98 logs ok.

## For your own paste

```
pip install servediff==0.4.131
servediff show 54559.log
servediff repeats 54559.log
```

`show` tells you where the file ends and what it never reached; `repeats` tells you what the
file says over and over, and when that started. On this paste it is a 39-line burst of
`memory allocation failed with OOM on device 0 while trying to allocate 20971520 bytes` inside
2.3 seconds at 11:33:26, and then 16 waits of 60 s each, the first of them beginning at
11:33:32 — five seconds after the burst. A 20 MiB allocation failing against 9.19 MiB of free
memory is not a slow start; it is a plausible reason the peers never met, and it is in the file
66 seconds before the first warning that gets quoted.
