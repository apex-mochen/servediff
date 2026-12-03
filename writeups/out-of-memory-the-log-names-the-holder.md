# torch.OutOfMemoryError: CUDA out of memory — the line already names the holder

The most-searched OOM in vLLM is the one where the person is sure there is room. The post
this log comes from is titled, in Chinese, *"why won't it start when the VRAM is enough"* —
vLLM 0.9.0, TP4, a Qwen model, a 95 GiB card
([discuss.vllm.ai/t/1234](https://discuss.vllm.ai/t/1234), 2025-07-30).

Here is the line that ended it, verbatim, one 622-character log line (wrapped here):

```
(VllmWorker rank=3 pid=445621) ERROR 07-30 15:07:33 [multiproc_executor.py:487]
torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 768.00 MiB. GPU 3 has a total
capacity of 95.00 GiB of which 600.06 MiB is free. Process 3617065 has 94.41 GiB memory in
use. Of the allocated memory 93.14 GiB is allocated by PyTorch, and 3.39 MiB is reserved by
PyTorch but unallocated. If reserved but unallocated memory is large try setting
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True to avoid fragmentation.  See documentation
for Memory Management (https://pytorch.org/docs/stable/notes/cuda.html#environment-variables)
```

Six numbers and a `PYTORCH_CUDA_ALLOC_CONF` hint. One of them answers the question the title
asks. servediff keeps five:

| fact | value | what it is |
|---|---|---|
| `torch.oom_device` | `3` | the card that ran out |
| `torch.oom_total_gib` | `95.00` | its capacity |
| `torch.oom_free_mib` | `600.06` | what was left at the moment of the request |
| `torch.oom_requested_mib` | `768.0` | what the allocator asked for |
| `torch.oom_holder_gib` | `94.41` | what `Process 3617065` was already holding |

## The arithmetic that ends the thread

600.06 MiB free, 768.00 MiB wanted: short by **167.94 MiB**. Meanwhile one process holds
**94.41 of the 95.00 GiB**. This is not a `gpu_memory_utilization` that was set too high, and
tuning the KV cache fraction cannot fix it — the card is already occupied by something that
is not this run. The trailing advice in the message (`expandable_segments:True`) is about
fragmentation, and the numbers say fragmentation is not the problem: only 3.39 MiB is
reserved-but-unallocated.

That reading is the entire point of pulling the line apart. As text it is one long sentence
whose last clause points at PyTorch's allocator documentation; as five facts it is a
statement about who holds the GPU.

## What two of these logs differ in

Because the numbers are facts, two OOM runs on the same box compare directly:

```
servediff diff before.log after.log
```

and rows like `torch.oom_free_mib 1 842.19 → 600.06` or `torch.oom_holder_gib <absent> →
94.41` say whether a leftover worker grew between the two, which is invisible when you read
each log on its own and see the same sentence twice.

## What this page does not say

- **Which** process `3617065` is. The PID is in the message and servediff does not keep it as
  a fact — a PID means nothing across two runs anyway.
- Whether that holder is a previous vLLM worker that never exited, a co-tenant, or the
  parent process of this run. The log does not distinguish them, so no tool can.
- What to kill, or whether `expandable_segments` would have helped. The numbers bound the
  answer (167.94 MiB short, 94.41 GiB held), they do not give the cause.

The log block is `tests/fixtures/vllm-forum-2025-07/qwen-vram-enough-but-oom.log`, extracted
from the forum's public JSON API. Six assertions on these facts are in `test_cli.py`
(`test_a_vram_is_enough_thread_names_the_process_holding_the_card`), including the one that
pins the absence: `"oom_holder_pid" not in f`.
