# Seven differences that were one file ending

> From the tool: `pip install servediff` — then `servediff show run.log` answers the same question about your log, with line numbers.

You have a server that never came up. You have the log of the healthy run before the
upgrade. `servediff diff hung.log healthy.log` is exactly the tool for that pair, and it
answers like this:

```
fact                             baseline                                 candidate                                status
api.chat_template_order          <absent>                                 system-first required (inline system ... only_candidate
compile.inductor_disabled        <absent>                                 user settings                            only_candidate
server.bind                      <absent>                                 http://0.0.0.0:8000                      only_candidate
server.scale_out                 <absent>                                 disabled                                 only_candidate
server.tasks                     <absent>                                 ['generate']                             only_candidate
serving.chat_template_content_format <absent>                             openai                                   only_candidate
startup                          <absent> ready                                                                     only_candidate
7 difference(s); 53 fact(s) identical. Absent means the log did not print it, not that it was off.
```

Seven rows, so seven differences — except six of them are not differences at all. That
hung file is the same corpus run stopped at line 121, just after it allocated its pool.
Everything below that line in the healthy run — the server block it bound, the tasks it
registered, the chat-template form it chose, and `startup: ready` — was never printed in
the other file, because the other file ends before those lines. The table lists them as
facts one run had and the other lacked, which is true of the file and false of the run.

The row that matters is `startup: ready`. That is the question the diff was made to
answer ("did it ever come up?"), and it comes back as a one-line row between five others
about chat templates and server tasks — an answer that is exactly the same whether the
run was still capturing graphs or whether it had crashed on a missing flag.

## What `show` says now

`servediff show hung.log` has named the stage a file stops in since 0.4.117:

```
note: the log stops after torch.compile at line 79: no line for KV cache allocation — a startup that
ends here says nothing about what came after it
```

The stage list used to end at CUDA graph capture, which is the last stage that prints a
line of its own. A startup that hangs *inside* capture therefore ended on a confident
line and got no note at all — the shape of [vLLM #70803](https://github.com/vllm-project/vllm/issues/70803),
whose log stops at `Breakable CUDA graph enabled` with no error and no exit. `server
ready` is a stage now:

```
note: the log stops after CUDA graph capture at line 78: no line for server ready — a startup that
ends here says nothing about what came after it
```

SGLang needed its own ladder: it prints no vLLM-shaped weight-loading fact, so the vLLM
stages never counted a stage as reached and an SGLang hang stayed silent. Its ladder is
pool size → capture → ready, and a log whose engine cannot be identified takes whichever
ladder fits the facts it has.

The fifth stage, the ladder and the two notes below land in the release after 0.4.117;
0.4.117 already prints the four-stage note on a log that stops.

## What `diff` says now

The comparison itself names the horizon. On the same run stopped earlier, at line 79:

```
note: baseline: the file ends after torch.compile at line 79, before KV cache allocation: a one-sided row is a
fact the other file printed later (kv_cache.cpu_node, kv_cache.group_sizes, kv_cache.max_concurrency, startup
certainly past it), not a fact this one lacked — --skip-absent compares only what both files could print
```

and, for the two facts that count what a file contains rather than what a run did:

```
note: baseline: shm.broadcast_stalls and shm.broadcast_wait_s count the waits this file contains: the run was
still waiting when the log ended, so a smaller number here is a shorter file, not a faster startup
```

`shm.broadcast_stalls 13 vs 49` was `changed` before, and it is the number a stuck
startup is judged by. 13 is not a smaller wait than 49; it is thirteen waits that made
it into the file.

`--skip-absent` already kept only the facts both files printed. The note points at it
because a hung file has dozens of one-sided rows and a reader scrolls past them.

## Why this is not cosmetic

The whole claim of the tool is that a diff over startup logs tells you what actually
differed on the server side. A file that ends is the single most common reason two
startup logs disagree, because the interesting log is usually the one that died. If that
case produces a table of differences that are only truncation, the tool has answered
`no vLLM or SGLang configuration lines recognised` in a more expensive way.

The check that keeps it honest is the corpus itself: of the 71 logs in `tests/fixtures`,
exactly four may claim a horizon — the shm-broadcast stall, the two compile-wait hangs,
and one CPU run that stops after allocating its pool — while no log that reported ready
may ever be called truncated. A two-line paste gets no note at all: nobody watched a
startup leave two lines.
