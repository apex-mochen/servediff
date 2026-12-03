"""Which log lines servediff reads nothing from.

A tool that claims to show "what the server actually ran with" is defined as much by
the lines it ignores as by the ones it reads. This report is that gap: for each log,
every line no rule matched, deduplicated by its shape (digits replaced with N), with
counts. It is what an external user should paste into an issue when a fact comes out
`<absent>` and they suspect the line was there.

Most of that gap is noise — route tables, ASCII banners, deprecation warnings, progress
bars, access logs — which no fact could ever come from. Flooding the report with it is
how a report stops being read, so noise is counted and grouped separately from the
shapes that might actually be a missed configuration line.
"""

from __future__ import annotations

import re
from collections import Counter
from pathlib import Path

from servediff.cli import (ANSI, BRACKET_TS, CURLY, LINE_RULES, _DIGITS, _normalize,
                           _rules_for, parse)

DIGITS = re.compile(r"\d+")

# A real multi-process log prefixes every line with who printed it and from where:
# ``(Worker_TP8 pid=123) INFO 11-06 12:00:00 [cuda.py:118] ...``. The noise patterns below
# describe the *message*, so they are tested against the message too, not only against a
# bare line — otherwise a whole traceback reads as "worth a look" just because each frame
# carries a `(EngineCore pid=…) ERROR … [core.py:…]` prefix. Only a prefix is ever stripped;
# the message itself is passed through untouched.
_PREFIX = (
    re.compile(r"\([^)]*pid=\d+\)\s*"),
    re.compile(r"(?:DEBUG|INFO|WARNING|ERROR|CRITICAL|VERBOSE)\b[:\s-]*"),
    # vLLM prints `INFO 10-28 11:26:34` — month-day, no year. A capture collected by a
    # container runtime instead starts `2026-08-05T18:07:02.262698603Z`: year, `T`, and
    # nanosecond fractions. The old form consumed only three fraction digits, left `698603Z`
    # glued to the message, and every traceback frame under that prefix then read as "worth
    # a look" (286 of 1 053 such lines across 70 real pastes).
    re.compile(r"(?:\d{4}-)?\d\d-\d\d[ T]\d\d:\d\d:\d\d(?:[,.]\d{1,9})?(?:Z(?=\s|$))?\s*"),
    re.compile(r"^-+\s+"),
    re.compile(r"^\[?[\w./]+\.py:\d+\]?\s*-?\s*"),
)


def message(line: str) -> str:
    """The line with its process/time/module preamble removed."""
    text = BRACKET_TS.sub("", ANSI.sub("", line)).translate(CURLY).strip()
    for _ in range(12):
        before = text
        for pattern in _PREFIX:
            if pattern.match(text):
                text = pattern.sub("", text, count=1).strip()
        if text == before:
            break
    return text


# Lines whose content is never configuration. Each pattern must be narrow enough that a
# real config line cannot match it: widening one of these silently hides a missed fact.
# They are matched against the *raw* line, not the shape, because collapsing digits
# destroys the input they key on (a 200 status becomes N).
NOISE = (
    # An InfiniBand NIC topology table (GB200 / HGX multi-node): the same grid as the
    # GPU one, one row per NIC, its chip names, and its legend.
    re.compile(r"^NIC\s*\d+: \S+$"),
    re.compile(r"^NIC\d+([\s]|$)"),
    re.compile(r"^NIC Legend:"),
    # `ldd` output: one absolute path per shared library, a dependency dump rather
    # than a runtime setting.
    re.compile(r"^/[\w./+-]+\.so[\w.]*$"),
    re.compile(r"Route: /\S*"),  # the HTTP route table
    re.compile(r"[\u2580-\u259f]{2,}"),  # box-drawing banners (██▄█▀)
    re.compile(r"\[\w+\.py:\d+\]\s*$"),  # banner lines that printed nothing after the tag
    re.compile(r"warnings\.warn\("),
    re.compile(r"DeprecationWarning|is deprecated, use"),
    re.compile(r"Loading (safetensors )?checkpoint shards"),  # tqdm progress bar
    # Two more progress bars from a CPU build (vllm#67598): the download gauge and the
    # weight-reconstruction gauge. Both print a bar, a percentage and a byte count, and
    # carry no setting.
    re.compile(r"^(Download|Reconstruction) complete:"),
    # Compile phase markers: they say the step began, never with what settings it ran — the
    # same reason "JIT kernel warmup starting" is noise below.
    re.compile(r"^Warming up model for the compilation\.\.\.$|^Warming up done\.$"),
    # Header of the OpenMP binding block whose detail lines now carry cpu.threads_bind_mode
    # and cpu.core_ids; the header alone says nothing.
    re.compile(r"^OpenMP thread binding info:"),
    re.compile(r'"(GET|POST) /[^"]*" \d{3}'),  # uvicorn access log
    re.compile(r"INFO:\s+(Started server process|Waiting for application startup)"),
    re.compile(r"Available routes are:"),
    # A paste that elides a repeated block: `...<42 lines>...` is the reporter saying "more of
    # the same", not a line the server printed.
    re.compile(r"^\.\.\.<\d+ lines>\.\.\.$"),
    # HF Hub's rate-limit notice: it describes how the weights were fetched, and every paste
    # that pulled a model without a token carries it.
    re.compile(r"sending unauthenticated requests to the HF Hub"),
    # `<frozen importlib._bootstrap_external>:123: FutureWarning: ...`: the frame is the
    # importer, the warning is a torch submodule being removed.
    re.compile(r"^<frozen [\w.]+>:\d+: FutureWarning"),
    # transformers' own deprecation of an argument, in three different phrasings (#47934's
    # paste carries `The ``use_fast`` parameter is deprecated and will be removed ...`).
    re.compile(r"parameter is deprecated and will be removed"),
    re.compile(r"^\s*`[\w.]+` is deprecated\."),
    # Python tracebacks: the root cause already lands in startup.error, the frames
    # themselves are never configuration.
    re.compile(r"^Traceback \(most recent call last\)"),
    re.compile(r'^\s*File "[^"]*", line \d+'),
    re.compile(r"^\s*[\^~]{3,}\s*$"),
    # The same caret line when the paste kept one caret instead of a run of them.
    re.compile(r"^\^$"),
    # A native backtrace from a crash dump (crashpad, torch's fault handler):
    # `frame #1: <unknown function> + 0x6a91532 (0x7f87… in /usr/local/lib64/…/libtorch_cpu.so)`.
    # A process that dies prints a hundred of these; none of them is a setting (vllm#49101).
    re.compile(r"^frame #\d+: "),
    re.compile(r"^During handling of the above exception|^Process \w+:|^Call stack:"),
    # The source lines a traceback echoes; each is part of a call, not a setting.
    re.compile(r"^\s*(self\.|return |raise |yield |assert |del |super\(\)|with |async with"
               r"|await |next\(|import |from )"),
    re.compile(r"^\s*(?:[\w.]+(?:,\s*[\w.]+)*|[\w.]+:\s*[\w.\[\]]+)\s*=\s*(?:await\s+)?[\w.]+\s*\("),  # `x = Y(` frame echo
    re.compile(r"^\s*[\w.]+\([^()]*(?:\([^()]*\)[^()]*)*\)(?:\))?\s*$"),  # `uvloop.run(run_server(args))`
    re.compile(r"^\s*[\w.]+\($"),  # a call split across lines: `super().__init__(`
    # A logging failure's own dump: the traceback is about logging, not about the server.
    re.compile(r"^(--- )?Logging error ---"),
    re.compile(r"^Message: |^Arguments: "),
    # Engine teardown, printed on every shutdown, with the settings of nothing.
    re.compile(r"\[shutdown\]|\[shutdown\]|trigger received signal=SIGTERM"),
    # Phase markers: they say a step began, never with what settings it ran.
    re.compile(r"JIT kernel warmup starting\.|Starting torch\.compile$"),
    # A per-machine absolute path, so it can never be equal across two boxes and no
    # setting hides inside it.
    re.compile(r"Using cache directory: |saved AOT compiled function to "),
    # Serving telemetry, printed while the server runs: a metric, not a startup setting.
    re.compile(r"Avg prompt throughput"),
    # Inter-process plumbing warnings and resource teardown.
    re.compile(r"resource_tracker: There appear to be"),
    re.compile(r"destroy_process_group\(\) was not called"),
    re.compile(r"No available shared memory broadcast block found"),
    re.compile(r"Guessing device ID based on global rank"),
    re.compile(r"The client socket cannot be initialized to connect to"),
    # The traceback's own terminator, which carries no message of its own.
    re.compile(r"^(SystemExit|KeyboardInterrupt)$"),
    # uvicorn's own shutdown narration.
    re.compile(r"^(Shutting down|Waiting for application shutdown"
               r"|Application shutdown complete|Started server process)\.?$"),
    # Text pasted from a bug-report template rather than printed by the server.
    re.compile(r"^#{2,} |^- \[[ x]\] "),
    # Framework diagnostics that name their own source file before saying anything.
    re.compile(r"^\S+\.py:\d+: (User)?Warning:"),
    re.compile(r"\[Autotuner\]: Autotuning process starts"),
    # Warmup progress: these four lines are per-worker markers printed while the same work
    # the compile/kernel facts already describe is being done. `Autotuning process ends`
    # closes a block whose start is above; `Tuning … 43%|` is a tqdm bar (it moves per poll,
    # so two reads of the same server differ by construction); `Compile and warming up model
    # for size 16384` repeats the range `compile.cached_range`/`compile.shape` carry; and
    # `Warming up DeepSeek V4 sparse MLA attention for mixed tokens=16` is the same. The
    # token-bucket set autotune actually used stays a fact, read by
    # `kernel.flashinfer_autotune` from `Running FlashInfer autotune with …`.
    re.compile(r"\[Autotuner\]: Autotuning process ends"),
    re.compile(r"\[AutoTuner\]: Tuning \S+:\s+\d+%\|"),
    re.compile(r"\[gpu_worker\.py:\d+\] Compile and warming up model for size \d+"),
    re.compile(r"\[flashinfer_sparse_mla_warmup\.py:\d+\] Warming up DeepSeek"),
    # Hugging Face renaming a processor class, not the server choosing anything.
    re.compile(r"\[transformers\] `\w+` is deprecated\."),
    # CPU pin-buffer warmup: a count of tensors and a duration, printed per worker while the
    # pin budget is being spent. The three lines are one process (`Allocating 18 CPU tensors…
    # … Completed CPU memory pinning: 18 tensors pinned in 0.491 s`), and the seconds differ
    # between two runs of the same build.
    re.compile(r"\[gpu_worker\.py:\d+\] (Allocating \d+ CPU tensors\.\.\."
               r"|Starting to pin memory in background\.\.\."
               r"|Completed CPU memory pinning: \d+ tensors pinned in [\d.]+ s)"),
    # The header that introduces the device-side detail read above; every word of it is in the
    # `hccl.device_error` line that follows.
    re.compile(r"^Error task reported by the device stream\.\[FUNC:"),
    # The Ascend kernel-launch cascade, layer by layer: `kernel launch submit failed` says what
    # `Failed to submit kernel task, retCode=…` already said, `aclrtLaunchKernelWithHostArgs
    # failed: 507001` adds only the acl status, `OpExecCache run fail.` and `This is an error in
    # DynamicQuant launch aicore` name the same submission from further inside. The two facts
    # (`hccl.kernel_submit` retCode and reason) are above them.
    re.compile(r"^kernel launch submit failed\.\[FUNC:"),
    re.compile(r"^aclrtLaunchKernelWithHostArgs failed: \d+"),
    re.compile(r"^Kernel launch from cache failed\.$"),
    re.compile(r"^OpExecCache run fail\.$"),
    re.compile(r"^This is an error in DynamicQuant launch aicore$"),
    # A ninja build log being replayed through the vLLM logger: compile lines, the linker's
    # output, and the bare "." line that ends a chunk. It is replayed under two prefixes
    # (`flashinfer_all_reduce.py` when the all-reduce build fails, `multiproc_executor.py` for
    # the sampling op), so the patterns match the build-log text rather than the prefix.
    re.compile(r"ninja: (?:Entering directory|build stopped: subcommand failed)"),
    re.compile(r"\] \[\d+/\d+\] "),
    re.compile(r"\] FAILED: \[code="),
    re.compile(r"\] c\+\+ \S+\.(?:o|so|cc|cu)(?: |$)"),
    re.compile(r"\] collect\d+: error: ld returned \d+ exit status"),
    re.compile(r"\] \.$"),
    # The PLE worker's side of a registration whose GPU-worker line (`PleOffload: registered N
    # PleOffloadLayer(s)`) is the fact, and EPLB's rearrange bracket, whose duration moves per
    # run: start marker, end marker and seconds all restate one operation.
    re.compile(r"worker\.py:\d+\] GPU worker \d+ registered \(dp_rank=\d+, tp_rank=\d+, layers=\["),
    re.compile(r"\[eplb_state\.py:\d+\] Rearranging experts"),
    re.compile(r"\[eplb_state\.py:\d+\] Rearranged experts"),
    # A JIT-compiled kernel warning whose only content is that the first run is slow, with the
    # flag that would skip it; which kernel was picked is the `kernel.gdn_prefill` fact above.
    re.compile(r"\[qwen_gdn_linear_attn\.py:\d+\] FlashInfer GDN prefill is JIT-compiled"),
    # The continuation half of the HCCL notify-wait message, split across two lines by the
    # framework: its operator details (`remote rank`, `notify id`, `stage`) are already in
    # `hccl.notify_wait`, and `communicator: none` adds no rank.
    re.compile(r"^ring-\w+\]; communication operator information: "),
    # A shell prompt from the box side (`root:tw_eval# CUDA_VISIBLE_DEVICES=0,1 python
    # cv_eval.py`), like the `$ ` form above: a command, not a server line.
    re.compile(r"^\S+@\S*# |^root:[^ ]*# "),
    # The launcher's own bookkeeping: which processes exited with what, printed beside the
    # failure it does not explain.
    re.compile(r"^exit codes: \[\d+(, \d+)*\]$"),
    # A wrapper script's own output, not the server's: the benchmark that launched vLLM
    # prints which config it is running. Auditing those lines finds no rule that could
    # ever read them, because they are not vLLM log lines.
    re.compile(r"^>>> |^\[spec_bench\]|^!!! "),
    # A bare `AssertionError` under a failed import check: the detail is the line above,
    # which is read as `kernel.module_missing` / `kernel.missing_lib`.
    re.compile(r"^AssertionError$"),
    re.compile(r"^I want to run inference of a \[specific model\]"),
    # `collect_env`, the block every bug report pastes. On ROCm it is ~180 lines and every
    # one of them reads like a setting, so it drowned the report. The version lines inside
    # it are facts (`env.*`); its scaffolding and machine inventory are not.
    re.compile(r"^Collecting environment information\.\.\.$"),
    re.compile(r"^=+$"),
    re.compile(r"^\s*(System Info|PyTorch Info|Python Environment|CUDA / GPU Info"
               r"|CPU Info|Versions of relevant libraries|vLLM Info|Environment Variables"
               r"|CPU)\s*:?\s*$"),
    re.compile(r"^Vulnerability .+:"),  # CPU mitigations: per-host, not a setting
    re.compile(r"^Flags:"),
    re.compile(r"^\s+(?:[a-z0-9_.+-]+ ){3,}"),  # the CPU flag dump wrapping onto more lines
    # The same dump continued at column 0: nothing but lowercase CPU-feature tokens. A real
    # setting line always carries a separator or a value after a colon — but so does an error
    # written as plain words, and "no kernel image is available for execution on the device"
    # is five lowercase words with no punctuation at all. Text alone cannot tell the two
    # apart, so this asks for the one thing a CPU dump has and a sentence does not: a
    # feature token with a separator inside it (`fxsr_opt`, `constant_tsc`, `avx512_vnni`).
    re.compile(r"^(?=.*\b[a-z0-9]+[_.][a-z0-9]+\b)(?:[a-z0-9_][a-z0-9_.+-]* ){4,}[a-z0-9_.+-]*$"),
    # A container runtime's device-capability list: `brand=tesla,driver>=470` repeated across
    # wrapped lines. It describes the driver's defaults, not the run.
    re.compile(r"^(?=.*brand=).*driver"),
    re.compile(r"^(?:GCC|Clang|Libc|Python platform)\s+version\s*:"
               r"|^Python platform\s*:"),
    re.compile(r"^(?:GCC|Clang|Libc) version\s*:"),
    re.compile(r"^CMake version\s*:"),
    re.compile(r"^(?:CUDA|MIOpen) runtime version\s*:"),
    re.compile(r"^vLLM Build Flags:"),
    re.compile(r"^\s*CUDA Archs: "),
    re.compile(r"^Could not collect$"),
    re.compile(r"^\[pip3\] (?:conch-triton-kernels|onnx|onnx-ir|onnxscript|onnxslim|pyzmq"
               r"|torchaudio|torchvision|onnxruntime)=="),
    re.compile(r"^(?:Architecture|CPU op-mode\(s\)|Address sizes|Byte Order|CPU\(s\)"
               r"|On-line CPU\(s\) list|Vendor ID|Model name|CPU family|Model|Thread\(s\) per core"
               r"|Core\(s\) per socket|Socket\(s\)|Stepping|Frequency boost|CPU\(s\) scaling MHz"
               r"|CPU max MHz|CPU min MHz|BogoMIPS|Virtualization|NUMA node\(s\)"
               r"|NUMA node\d+ CPU\(s\)|L1d cache|L1i cache|L2 cache|L3 cache)\s*:"),
    re.compile(r"^(?:Is debug build|CUDA used to build PyTorch|XPU used to build PyTorch"
               r"|CUDA_MODULE_LOADING set to|Nvidia driver version|cuDNN version|MIOpen runtime"
               r"|Is XNNPACK available|Is CUDA available|Is XPU available|GPU Topology)\s*:"),
    re.compile(r"^\s+(?:Could not collect|CUDA Archs:)"),
    # One wheel per GPU architecture, so this list is a build artifact, not a setting; on a
    # ROCm box it is ~40 identical lines.
    re.compile(r"^\[pip3\] amd-(?:torch|torchvision)-device-"),
    re.compile(r"^\[conda\] Could not collect"),
    # The launch command pasted into a bug report, wrapped with `\` continuations. It is the
    # user's shell history, not output: the server prints its own args as "non-default args".
    re.compile(r"^\s*--\S+(?: \S+)* ?\\?$"),
    re.compile(r"^(?:vllm|python3?|sglang) [^\n]*\\$"),
    # The tail of a wrapped LD_LIBRARY_PATH value, which the env-var rule already reads.
    re.compile(r"^[a-z0-9_.-]+/(?:lib|site-packages)"),
    # The pip inventory: one line per installed wheel. A CUDA container lists ~35 of them
    # and only a few decide kernels, which the [pip3] rule already reads.
    re.compile(r"^\[pip3\] \S+=="),
    re.compile(r"^=+[^=]*=+$"),
    # GPU topology and rocm-smi print the machine, not the run: the grid, its legend, the
    # Numa Nodes table, and the weight / hops / link-type matrices an 8-GPU box emits.
    re.compile(r"^GPU\d+[\t ]"),
    re.compile(r"^GPU\[\d+\]\s*.{0,3}:\s*\(Topology\)"),
    re.compile(r"^GPU \d+: "),
    # A multi-GPU box lists them on one line, `GPU 0,1,2,3,4,5,6,7: NVIDIA H20`, and its
    # capability row the same way.
    re.compile(r"^GPU [\d,]+: |^GPU [\d,]+ Compute Capability: "),
    # The topology matrix header: tab-separated column names, never a run's output.
    re.compile(r"^(?=.*CPU Affinity).*\t"),
    # A reporter's note inserted into the paste, the whole line one parenthetical.
    re.compile(r"^\([^()]*\)$"),
    re.compile(r"^Legend:"),
    re.compile(r"^[A-Z#]{1,4}\s+=\s"),
    re.compile(r"^(?:Hypervisor vendor|Virtualization type|Hypervisor)\s*:"),
    re.compile(r"^uv is set$"),
    # A variable printed with its name but no value: present, unset.
    re.compile(r"^[A-Z][A-Z0-9_]{2,}=$"),
    re.compile(r"^(?:CUDA_VISIBLE_DEVICES|NVIDIA_VISIBLE_DEVICES|VLLM_CACHE_ROOT)="),
    # A report written around the logs: Markdown bullets, bold sentences, and the wrapper
    # lines that never appear in engine output.
    re.compile(r"^-\s+\S|\*\*"),
    re.compile(r"^`"),
    re.compile(r"^(?:I have tried|I tried|Steps to reproduce|Expected behavior"
               r"|Actual behavior|Additional context|Environment)\s*:"),
    # NOTE: the "prose sentence" rule below is applied only to lines that carry no log
    # preamble (see is_noise). Engine messages are English sentences too, so matching them
    # as prose silently hid real settings: `Padding mamba page size by 20.75% …` and
    # `Explicitly set (4.0/30.69) GiB for KV cache on node 0.` were both swallowed.
    # SGLang's own housekeeping: package inventory lines (`name: Module Not Found`), per-NIC
    # staging buffers with their addresses, NIXL agent chatter, and the kill sequence.
    re.compile(r"^[a-z][a-z0-9_.+-]*: (?:Module Not Found|\d)"),
    re.compile(r"^StagingBuffer allocated: |^Staging buffer using cudaMalloc"),
    re.compile(r"^NIXL INFO|^Initialized NIXL agent|^Backend UCX was instantiated"),
    # The listening banner and the second line of the FP8 warning: the fact is the warning's
    # first line (`kv_cache.fp8_scaling`), the consequence sentence adds nothing to diff.
    # A pasted launch command is shell history, and the second Triton line is the
    # consequence of the first (`triton.drivers` is the fact).
    # Anything after a shell prompt is the command somebody typed, never what the server
    # resolved: sglang#52318 pastes `$ PYTHONPATH=<main @ …> python3 -m sglang.launch_server
    # --mem-fraction-static 0.85`, which reads as six settings and none of them applied.
    re.compile(r"^\$\s|^vllm serve "),
    re.compile(r"^Triton not installed or not compatible"),
    re.compile(r"^INFO:\s+Uvicorn running on http"),
    re.compile(r"^This may lead to less accurate results!$"),
    re.compile(r"^Start of pd disaggregation warmup"),
    # A crash prints four dumps around the exception: the config (read as facts), the
    # scheduler input and stats (per-step, huge), the fatal-error marker and the exception
    # chain. Only the config and the cause line survive; the rest is the same event repeated.
    re.compile(r"\[dump_input\.py:\d+\] Dumping scheduler (?:output|stats)"),
    re.compile(r"\[core\.py:\d+\] (?:EngineCore encountered a fatal error|"
               r"The above exception was the direct cause|Traceback \(most recent call last\))"),
    re.compile(r"^TimeoutError$"),
    re.compile(r"\[multiproc_executor\.py:\d+\] Parent process exited"),
    re.compile(r"(?:INFO:\s+)?Finished server process \[|Application shutdown complete$"),
    # One per rank at connect time; the addresses differ by rank, nothing to diff.
    re.compile(r"\[p2p_nccl_engine\.py:\d+\] .*ncclCommInitRank Success,"),
    # multiprocessing's own shutdown noise, including the two-line warning continuation.
    re.compile(r"multiprocessing/resource_tracker\.py:\d+: UserWarning|^\s+warnings\.warn\("),    re.compile(r"^Received sigquit from a child process|^kill_process_tree called"),
    # The broadcast line is a load signature, not a configuration one: a rank is waiting for
    # a shared-memory slot another rank has not released. Its text is identical every time,
    # which is why it is noise here and a whole writeup elsewhere.
    re.compile(r"^No available shared memory broadcast block found in \d+ seconds"),
    # A card without symmetric-memory support says so once per rank; it is a property of the
    # box and the same run prints it again, so nothing about the run changes with it.
    re.compile(r"\[symm_mem\.py:\d+\] SymmMemCommunicator: Device capability [\d.]+\s+not supported"),
    # Advice about where to put the model argument, and the warmup's own start line: the
    # settings behind them are `args.source` and `chat.template_warmup`.
    # The forum strips the backticks around `vllm serve`, so both spellings arrive.
    re.compile(r"\[argparse_utils\.py:\d+\] With (?:`vllm serve`|vllm serve), you should provide the model"),
    re.compile(r"\[serving_chat\.py:\d+\] Warming up chat template processing"),
    # The chat-template failure is already `chat.template_warmup: failed`; this line is the
    # exception class plus transformers' version note, which belongs in the fix, not the diff.
    re.compile(r"\[serving_chat\.py:\d+\] vllm\.entrypoints\.chat_utils\.ChatTemplateResolutionError"),
    # `cuda_graph` already says disabled and the args say why (enforce_eager); this line is
    # the engine repeating the consequence, and on a non-eager box it never appears.
    re.compile(r"\[vllm\.py:\d+\] Cudagraph is disabled under eager mode"),
    # The engine core announces where it waits for the front-end, and the platform line is
    # `engine.platform`
    re.compile(r"\[core\.py:\d+\] Waiting for init message from front-end"),
    # Ray's own client chatter: cluster address, the connection, and the placement group it
    # creates. These differ per host and say nothing about the engine's configuration;
    # `parallel.world_size` and `parallel.roles` are the settings.
    re.compile(r"INFO worker\.py:\d+ -- (?:Connecting to existing Ray cluster|Connected to Ray cluster)"),
    re.compile(r"\[ray_utils\.py:\d+\] No current placement group found\. Creating a new placement group"),
    # The env-var copy prints the full per-worker list and a path to exclude entries; the
    # prefix list is `ray.env_prefixes`, and the overwrite warnings repeat once per worker.
    re.compile(r"\[ray_env\.py:\d+\] (?:Copying the following environment variables|To exclude env vars from copying)"),
    re.compile(r"\[system_utils\.py:\d+\] Overwriting environment variable (?:LD_LIBRARY_PATH|PYTHONPATH)"),
    re.compile(r"\[worker_base\.py:\d+\] Missing `shared_worker_lock` argument from executor"),
    # Prefetch progress is a byte counter printed per file per worker.
    # CuTeDSL warmup prints this on every worker when the model has no CuTeDSL kernels; it is
    # the same line on every such run, and `compile.fusions` already says what was compiled.
    re.compile(r"\[cutedsl_warmup\.py:\d+\] Skipping CuTeDSL warmup because no compile units were requested"),
    # The plugin group prints one header and one footer around the list; `plugins.loaded` is
    # the list itself.
    re.compile(r"\[__init__\.py:\d+\] (?:Available plugins for group|All plugins in this group will be loaded)"),
    # One per rank at import time; `nccl.version` is the number, this is only "found it".
    re.compile(r"\[utils\.py:\d+\] Found nccl from library libnccl\.so"),
    # One per rank: the handle names the peers and a shared-memory address. The ranks are
    # `parallel.roles`; the address changes every run.
    re.compile(r"\[shm_broadcast\.py:\d+\] vLLM message queue communication handle: Handle\("),
    # A legacy worker that does not implement the block-manager interface: the warning fires
    # once per rank on the same run and says nothing that differs between two runs.
    re.compile(r"\[utils\.py:\d+\] Methods determine_num_available_blocks,device_config"),
    # The wrapper that follows a worker crash: `startup.error` has the exception, these three
    # lines are the marker, one echoed source line and a caret.
    re.compile(r"\[multiproc_executor\.py:\d+\] (?:WorkerProc failed to start\.|\s*\[PPMissingLayer\(\)|\s*\^)"),
    re.compile(r"^CUDA available: (True|False)"),
    re.compile(r"^GPU \d+ Compute Capability: "),
    re.compile(r"^NVIDIA Topology:|^\t"),
    # SGLang's macOS report: the machine, not the run. An M-series box decides kernels by its
    # chip and Metal version, which are properties of the box, like the CPU flag dump.
    re.compile(r"^(?:MPS available|macOS Version|macOS Build|Apple Silicon|Unified Memory"
               r"|CPU Cores \([^)]*\)|Metal Support|GPU Cores)\s*:"),
    # Source code echoed around the logs: a Triton patch diff, a frame's assignment, a bare
    # closing bracket. A log line states `name: value` or a sentence, never this.
    re.compile(r"^\+\s|^[)\]}{]"),
    re.compile(r"^\s*[a-z_][\w.]*\s*="),
    # A bare attribute expression (`tensor.offset`), a frame echo whose name is upper case
    # (`WTYPE = scalar_types.uint8b128`), and a call left open across lines. A log line never
    # ends in `(` and never states an expression with nothing to say about it.
    re.compile(r"^[a-z_][\w]*(?:\.[A-Za-z_]\w*)+$"),
    re.compile(r"^[A-Z][A-Z0-9_]+ (?:=|\+=) "),
    re.compile(r"^\s*\S.*\($"),
    # `\b` sits after the keyword, not after the space: a loop or branch whose condition is a
    # quoted string (`if "W4A4" in name:`) put a non-word character right after the space, so
    # the boundary test failed and the line stayed in the report.
    re.compile(r"^\s*(?:if|elif|else|for|while|try|except)\b"),
    re.compile(r"^\.\.\.$"),
    # A reproducer script pasted into an issue body, which is not a log at all: a function
    # definition, a module-level tuple unpack, a subscripted assignment, a print. A log line
    # states `name: value` or a sentence, and never starts with one of these.
    re.compile(r"^(?:def|class)\s+[A-Za-z_]\w*[(:]"),
    re.compile(r"^[A-Za-z_]\w*(?:\[[^\]]*\])?(?:, [A-Za-z_]\w*(?:\[[^\]]*\])?)+ (?:=|\+=) "),
    re.compile(r"^[A-Za-z_][\w.]*\[[^\]]*\] (?:=|\+=|\() "),
    re.compile(r"^\s*print\("),
    # The rest of the same script: a section comment, a bare loop keyword, a string literal
    # standing alone, and a call continued on the next line (a log line never ends in a comma).
    re.compile(r"^#"),
    re.compile(r"^(?:continue|pass|break)$"),
    re.compile(r"^[A-Za-z_]\w*\s+\+= "),
    re.compile(r"^\s*f?[\"']"),
    re.compile(r"^\s*.*,\s*$"),
    # The other half of a call split across lines: a bare argument list
    # (`8, 96, 128, conv_kernel_size=4, num_spec=5`, `groups, KVCacheLayout.BLHNC`) and a
    # continuation that closes a parenthesis without ever starting a statement
    # (`…routing_input_mode=…), wp))(ml)`). A log line is a statement -- it starts with a word
    # and says something about it -- so it never consists of arguments alone. The first token
    # is required to be a bare name, which is what keeps `CUDA_VISIBLE_DEVICES=0,1,2,3` and
    # `NVIDIA_DRIVER_CAPABILITIES=compute,utility` out: those are facts, and the env-var rule
    # reads them.
    re.compile(r"^\s*[A-Za-z_0-9][\w.]*(?:,\s*(?:[A-Za-z_0-9][\w.]*"
               r"|[A-Za-z_][\w.]*=[^\s,)]+))+\s*$"),
    re.compile(r"^(?=.*,\s*[A-Za-z_]\w*=)(?=.*\)\)).*\)\s*$"),
    # A conditional expression standing alone (`run(a) if a.cmd == "run" else compare(a)`):
    # it picks between two values, so there is no subject for it to say anything about. The
    # line is required to *begin* with a call, which is what keeps a warning that merely
    # contains both keywords (`… if available else falling back … (set X=0 to disable)`) out of
    # the noise table. The wider `if … else … )` shape was measured first and rejected: it ate
    # exactly that warning.
    re.compile(r"^[A-Za-z_][\w.]*\([^()]*\)\s+if\s+.+\s+else\s+.+\)$"),
    # A month later, `collect_env` brought its whole package inventory with it: four reports
    # carried ~41 `[conda]` rows each, and every row reads like a version fact. The `[pip3]`
    # form above is already read for the few wheels that decide kernels; the `[conda]` table is
    # the same inventory one column-format away, so the same policy applies. `[conda] Could not
    # collect` was already here; this covers the rows.
    re.compile(r"^\[conda\] \S+"),
    # A pasted reproducer's *expression* lines, which the statement-shaped rules above still
    # miss: an f-string (a real log line never carries `f"…{…}"`), a tuple/dict entry built
    # inside a call, a nested call closed twice on one line, a bare name that only closes a
    # parenthesis, a lone `[`, an annotation-only assignment, a comparison whose left operand
    # was on the previous line, and the continuation of a boolean condition.
    re.compile(r"\bf[\"']\{"),
    re.compile(r"^(?:async\s+(?:def|with|for)\b|async\s+def\b)"),
    re.compile(r"^[A-Za-z_]\w*:\s*[A-Za-z_][\w\[\], ']*=\s"),
    re.compile(r"^!=\s*\("),
    re.compile(r"^\s*\[\s*$"),
    re.compile(r"^\s*[A-Za-z_][\w.]*\)\s*$"),
    re.compile(r"^\s*[A-Za-z_][\w.]+\(.*\)\)\s*$"),
    re.compile(r"^(?:and|or)\b.*\)\s*$"),
    # The two rules above, widened by the dotted attribute names the same scripts use:
    # `layer.output_size_per_partition, layer.input_size_per_partition = N, K` is a tuple
    # assignment with qualified names, and `layer.weight_global_scale, layer.workspace, N, K)`
    # is the argument list that closes the call it came from.
    re.compile(r"^[A-Za-z_][\w.]*(?:, [A-Za-z_][\w.]*)+ (?:=|\+=) "),
    re.compile(r"^\s*[A-Za-z_0-9][\w.]*(?:,\s*(?:[A-Za-z_0-9][\w.]*"
               r"|[A-Za-z_][\w.]*=[^\s,)]+))+\s*\)\s*$"),
    # A parenthesized expression whose value is then used by attribute
    # (`(r / 'pressure-native-inputs.json').write_text(…)`). The wider
    # `^\(.*\)$` was measured first and rejected: it ate 31 real vLLM lines,
    # every one of them a `(EngineCore pid=…)` log entry.
    re.compile(r"^\s*\(.*\)\.[A-Za-z_]"),
    # The last three script shapes this batch brought: a tuple of layer specs whose line ends
    # the `for … in (` header it belongs to, a one-line call chain
    # (`tf.AutoModel….from_config(cfg).to(…).save_pretrained(path)`), and a `try` block's
    # `finally:`, which the keyword rule above lists every sibling of except this one.
    re.compile(r"^\s*\(.*\)\s*:\s*$"),
    re.compile(r"^\s*[A-Za-z_][\w.]*\(.*\)(?:\.\w+\(.*\))+\s*$"),
    re.compile(r"^\s*finally\s*:"),
    # Page-cache prefetch progress: three shapes per checkpoint (started, percentage,
    # finished), printed once per rank. They report I/O the weights already imply and the
    # percentage line is the only one that moves. A `RayWorkerWrapper` prefix hid them from
    # the one-level glob for two releases; the recursive audit found them.
    re.compile(r"\[weight_utils\.py:\d+\] Prefetching "),
    # vLLM's advice block, which it prints under every CUDA error: what to search for, why the
    # stacktrace may lie, which env var to set, which build flag to use. Four lines, identical
    # across every crash paste, and `startup.error` / `cuda.error` already hold the error above
    # them. Read as findings, a single illegal-memory-access paste contributed twelve lines.
    re.compile(r"Search for `cuda\w+' in https?://"),
    re.compile(r"CUDA kernel errors might be asynchronously reported at some other API call"),
    re.compile(r"For debugging consider passing CUDA_LAUNCH_BLOCKING=1"),
    re.compile(r"Compile with `?TORCH_USE_CUDA_DSA"),
    # PyTorch's C++ exception header, which names the throw site and then hands over to a
    # `what():` line and a native stack: `Exception raised from sendBytes at
    # /pytorch/torch/csrc/distributed/cNd/Utils.hpp:61 (most recent call first):`.
    re.compile(r"Exception raised from \w+ at /"),
    # TileLang's JIT chatter: one line when a kernel starts and one when it finishes. The start
    # line carries the kernel name (`kernel.tilelang_jit`); the finish line only repeats it.
    re.compile(r"TileLang completes to compile kernel `\w+`"),
    # Triton loading one cached cubin per kernel at startup: `[triton] load_binary START: <name>`.
    re.compile(r"\[triton\] load_binary (?:START|END): "),
    # The AOT path a compile read back from disk. A cache directory is per-machine (see `Using
    # cache directory: ` above), so this can never be equal across two boxes and states no
    # setting; the graph-range load beneath it is read as `compile.cache_load`.
    re.compile(r"Directly load AOT compilation from path "),
)

# A line that is nothing but the prefix: `(EngineCore pid=3811)`.
_BARE_PREFIX = re.compile(r"^\s*\([^)]*pid=\d+\)\s*$")
_COMMENT = re.compile(r"\s+#\s.*$")


def shape(line: str) -> str:
    """The line with numbers collapsed, so progress bars and ports group together."""
    return DIGITS.sub("N", BRACKET_TS.sub("", ANSI.sub("", line)).strip())


def unread(text: str) -> Counter:
    """Count the lines no rule reads, keyed by shape.

    Applies the same normalisation parse() does before matching, so a line appears here
    only when the parser really reads nothing from it.
    """
    return unread_samples(text)[0]


def unread_samples(text: str) -> tuple[Counter, dict[str, str]]:
    """(counts by shape, one raw line per shape), for classifying without losing digits."""
    counts: Counter = Counter()
    samples: dict[str, str] = {}
    in_doc = False
    for raw in text.splitlines():
        line = _normalize(raw)
        stripped = line.strip()
        # A docstring echoed by a pasted script: prose between two `"""`, which no log line
        # ever carries, so it is noise rather than a setting this tool failed to read.
        if in_doc:
            in_doc = stripped.count('"""') % 2 == 0
            continue
        if stripped.startswith('"""') or stripped.endswith('"""'):
            in_doc = stripped.count('"""') % 2 == 1
            continue
        if not line.strip():
            continue
        if "non-default args:" in line or "server_args=" in line:
            continue  # consumed as argument dicts, not by line rules
        # `_rules_for` answers the same question as the flat loop over LINE_RULES, but on a
        # repeated line it only re-runs the rules that matched its shape last time: on a
        # 96 MB capture the flat loop here was most of a ninety-second audit.
        if _rules_for(line):
            continue
        key = _DIGITS.sub("N", stripped)
        counts[key] += 1
        samples.setdefault(key, line.strip())
    return counts, samples


_LOG_LEVEL = re.compile(r"\b(?:INFO|WARNING|ERROR|DEBUG|CRITICAL)\b")
_PROSE = re.compile(r"^[A-Z][a-z']+\s[^:=]{40,}[.]$")


def is_noise(raw_line: str) -> bool:
    if _BARE_PREFIX.match(raw_line):
        return True
    if any(pattern.search(raw_line) for pattern in NOISE):
        return True
    # The message without its preamble, and again with a trailing `# comment` gone: a
    # traceback echoes sources with comments in them (`_find_cuda_home()  # CUDA home`).
    stripped = message(raw_line)
    for candidate in (stripped, _COMMENT.sub("", stripped)):
        if candidate and any(pattern.search(candidate) for pattern in NOISE):
            return True
        # Prose written around a log is noise; a message the engine printed is not, even
        # when it happens to be a sentence. Without this gate the audit reports
        # "nothing worth a look" while hiding settings it failed to read.
        if candidate and not _LOG_LEVEL.search(raw_line) and _PROSE.search(candidate):
            return True
    return False


def split(counts: Counter, samples: dict[str, str]) -> tuple[Counter, Counter]:
    """(shapes worth a look, noise), both preserving their counts."""
    noise: Counter = Counter()
    look: Counter = Counter()
    for line, count in counts.items():
        (noise if is_noise(samples.get(line, line)) else look)[line] = count
    return look, noise


def _rows(lines: list[str], counts: Counter) -> None:
    for line, count in counts.most_common()[:200]:
        lines.append(f"  {count:>4}  {line[:150]}")


def reads_nothing(text: str) -> bool:
    """True when no rule produced a single fact from this text.

    This is the question a corpus audit has to answer before it answers the other one.
    Unread lines split into noise and shapes, and a file whose lines are all noise reads as
    clean; a reproducer script pasted into an issue does exactly that. If nothing was read
    at all, "nothing worth a look" is true and useless: the reader needs to know that this
    file is not a startup log, or not one this tool can read.
    """
    return not parse(text)["facts"]


def report(path: Path, text: str, limit: int = 0, everything: bool = False,
           known: set[str] | None = None, facts: int | None = None) -> str:
    """One block per log: totals first, then shapes, noise separated out.

    `known` is the set of shapes an earlier `--write-baseline` recorded: they are still
    counted but not listed, so a log that already passed once does not re-print the same rows
    every run. The line is reported as accepted, not as read: nothing changed about the parser.
    `facts` is passed in when the caller already parsed the text; otherwise it is parsed here.
    """
    if facts is None:
        facts = len(parse(text)["facts"])
    counts, samples = unread_samples(text)
    lines = [f"{path}: {sum(counts.values())} unread line(s), {len(counts)} shape(s)"]
    # An empty file and an unread file are two different failures: nothing was ever written
    # (a crashed command, `> log` on the wrong shell, a TTY that never flushed) versus a
    # paste full of lines that no rule knows. Naming them the same blames the parser for a
    # log that does not exist, which is the one case the reader can fix in a minute.
    blank = sum(1 for line in text.splitlines() if line.strip())
    if facts == 0:
        if not blank:
            lines.append("  0 line(s): this file is empty — the command wrote nothing, or"
                         " its output went to another file")
        else:
            lines.append("  0 facts: not one configuration line in this file is recognised —"
                         " an unread file is not a clean one")
    if not counts:
        if not blank:
            lines.append("  nothing to read: there is no line in this file")
        else:
            lines.append("  nothing unread: every non-empty line matched a rule")
        return "\n".join(lines)
    look, noise = split(counts, samples)
    hidden = {}
    if known:
        hidden = {line: count for line, count in look.items() if line in known}
        look = {line: count for line, count in look.items() if line not in known}
    if look:
        lines.append(f"  {sum(look.values())} line(s) worth a look — no rule reads them and"
                     " they are not routes, banners, deprecations, progress bars or access logs:")
        rows = Counter(look).most_common(limit or None)
        for line, count in rows:
            lines.append(f"  {count:>4}  {line[:150]}")
    else:
        lines.append("  nothing new: every shape worth a look is already in the baseline."
                     if hidden else
                     "  nothing worth a look: every unread line is noise.")
    if hidden:
        lines.append(f"  {sum(hidden.values())} line(s) in {len(hidden)} shape(s) are in the"
                     " baseline: accepted earlier, still unread by any rule")
    if noise and (everything or not look):
        lines.append(f"  {sum(noise.values())} line(s) of noise"
                     f" (routes, banners, deprecations, progress bars, access logs):")
        _rows(lines, noise)
    elif noise:
        lines.append(f"  {sum(noise.values())} line(s) of noise (routes, banners, deprecations,"
                     " progress bars, access logs); --everything to list them")
    return "\n".join(lines)
