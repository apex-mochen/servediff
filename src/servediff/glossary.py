"""What each fact key means, and what it does not tell you.

`show` prints our reading of a log. A reader who does not know what
`kv_cache.max_concurrency` counts cannot use that reading, and the only place the
meaning lived was the comment above the regex that produced it -- in the source.

One entry per key, or per family when the family shares a meaning (`env.pip.*` is
always "this wheel was importable"). `lookup` takes the longest matching prefix, so
an exact key wins over its family.

Every entry keeps the same shape: what the number is, what it is measured in, and
the thing a reader is most likely to assume wrongly about it. The `trap` field is the
one that pays for the entry: a fact that reads as an answer but answers a slightly
different question is how a diff gets misread.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Gloss:
    what: str
    unit: str
    trap: str = ""


GLOSSARY: dict[str, Gloss] = {
    # -- environment ----------------------------------------------------------------
    "env": Gloss(
        "The environment the server ran in: the collect_env block vLLM asks every bug "
        "report to paste, plus SGLang's equivalent. `env.pip.*` says whether a wheel was "
        "importable and at which version; `env.var.*` is an environment variable the "
        "server printed; `env.ulimit.*` is the process limit.",
        "versions, paths, environment variables",
        "a version here is a wheel that imported, not necessarily the kernel that ran, "
        "and two runs on the same versions can still differ in what they selected -- "
        "read env next to the other facts, never instead of them",
    ),
    # -- the run itself -------------------------------------------------------------
    "engine": Gloss(
        "Which build served: version string, git sha when the log carries one, platform "
        "it ran on, engine.init_s for construction time. Two logs whose facts are identical "
        "but whose versions differ are not the same run, because the reading rules change.",
        "version, sha, seconds",
        "init_s is engine construction (weights, compile, cache sizing) and excludes a "
        "model download that happened before the process started",
    ),
    "engine.init_s": Gloss(
        "How long the engine took to construct, as the engine itself timed it.",
        "seconds",
        "it ends when init returns, so the first CUDA graph capture and any lazy warmup "
        "that happens on the first request are outside it",
    ),
    "model_runner": Gloss(
        "A marker, not a number: the log came from the V1 engine (gpu_model_runner).",
        "a label",
        "the V0 engine printed a different runner line, so a V0-vs-V1 comparison shows as "
        "this key appearing rather than changing",
    ),
    "model": Gloss(
        "What was served: architecture, max length, supported tasks, and the dtype the "
        "weights were cast to. model.cast is the pair `checkpoint dtype -> running dtype`.",
        "names, token counts, dtypes",
        "architecture is what the config declared; the backend keys are what the build "
        "actually ran with for that architecture",
    ),
    "model.max_len_fit": Gloss(
        "The longest sequence the engine says this card could serve, computed at the same "
        "per-token cache cost as the length it just refused.",
        "tokens",
        "it assumes one request at max_model_len; with `--max-num-seqs` above one the cache is "
        "shared, so the length that fits drops below this estimate",
    ),
    "model_loading": Gloss(
        "The loader's own accounting of reading the checkpoint: GiB resident after load "
        "and the seconds it took.",
        "GiB, seconds",
        "the GiB here is what the weights occupy, not what the card used -- CUDA context, "
        "allocator and non-torch buffers are outside it",
    ),
    "model_init": Gloss(
        "Time spent constructing the nn.Module before weights are read.",
        "seconds",
        "on a big model this is often small next to model_loading; a change here points at "
        "transformers or model code, not at the disk",
    ),
    "weights": Gloss(
        "Where the weights came from and how they were read: format, filesystem, cache, "
        "download and load seconds, checkpoint size, dtype, available RAM, and whether "
        "prefetch was possible (weights.prefetch says why not).",
        "GiB, seconds, MiB/s",
        "download_s is the network leg only; a slow startup on a local disk shows in "
        "load_s and in `weights.prefetch: disabled (...)`, not in download_s",
    ),
    # -- memory -------------------------------------------------------------------
    "gpu": Gloss(
        "Per-device memory accounting, phase by phase: total and free before weights, the "
        "budget the utilization fraction allows, what was consumed after profiling, what "
        "CUDA graphs reserved, and the peak activation the profile run saw.",
        "GiB; utilization is a fraction of total",
        "free_gib is measured before anything is loaded, and the OOM that follows is "
        "judged against consumed_gib -- the two are not the same pool",
    ),
    "gpu.model": Gloss(
        "The card the log named.",
        "a name",
        "vLLM prints it once per process in some versions; on a multi-GPU box it is the "
        "card the rank reporting happened to run on",
    ),
    "gpu.utilization_effective": Gloss(
        "The utilization fraction the run actually reached (consumed / total), which vLLM "
        "prints as `equivalent to --gpu-memory-utilization=X`.",
        "fraction of total device memory",
        "the value you passed and the value reached are different facts; a run that asked "
        "for 0.90 and reached 0.77 has 13% of the card idle, and that is the number to "
        "compare before blaming the model",
    ),
    "gpu.utilization_to_match_kv_cache": Gloss(
        "What --gpu-memory-utilization you would have had to pass to get the KV cache you "
        "asked for.",
        "fraction of total device memory",
        "it is advice printed after the engine failed to fit the cache, so it describes a "
        "configuration that was never run",
    ),
    "kv_cache": Gloss(
        "The cache the engine sized after profiling: GiB and tokens it holds, the sequence "
        "length and concurrency that implies, its dtype and block layout, and anything the "
        "engine had to pad or set aside.",
        "GiB for sizes, tokens for tokens, sequences for concurrency",
        "this is what the engine decided the cache is, after auto-fitting; what you asked "
        "for is in arg.kv_cache_dtype / kv_cache.requested_gib",
    ),
    "kv_cache.max_concurrency": Gloss(
        "How many concurrent sequences the cache holds at the per-request token count the "
        "same sentence names.",
        "sequences",
        "it divides by that sentence's token count, not by your real request size -- at "
        "half the length you get roughly twice the concurrency",
    ),
    "kv_cache.tokens": Gloss(
        "Total tokens the cache can hold, across all sequences.",
        "tokens",
        "tokens are the invariant here; the GiB moves with the dtype and the block layout",
    ),
    "kv_cache.needed_gib": Gloss(
        "What the cache would have to hold to serve one request at the model's max seq len, "
        "as the refusal line computes it.",
        "GiB",
        "it is the length you asked for multiplied by this build's per-token cache cost; it "
        "does not tell you which of the two moved between two runs",
    ),
    "kv_cache.available_gib": Gloss(
        "What was left for the cache at the moment of the check, after weights, activations, "
        "CUDA graphs and warmup inside `gpu_memory_utilization`.",
        "GiB",
        "it shrinks when capture sizes or warmup grow, so the same card can pass one build "
        "and fail another at the same flags",
    ),
    "kv_cache.requested_gib": Gloss(
        "The cache size you asked for, when the version supports sizing it directly "
        "(--kv-cache-memory) instead of through a utilization fraction.",
        "GiB",
        "asking is not getting: the engine prints what it actually allocated next to it, "
        "and the difference is what a later short-sequence OOM is about",
    ),
    "kv_cache.non_kv_gib": Gloss(
        "The part of the memory split that is not the KV cache: weights plus the buffers "
        "the engine keeps outside it.",
        "GiB",
        "in the extensible-cache split this is a residual, so it grows when the cache "
        "shrinks without any weight changing",
    ),
    "kv_cache.padding_waste": Gloss(
        "The upper bound the cache planner prints for KV memory that padding layers could "
        "waste, added so caches with different block sizes share one page layout "
        "(kv_cache.padding_layers says how many layers).",
        "percent of KV memory, as an upper bound",
        "the log says 'may waste at most', so this is not the measured waste of an "
        "allocated cache: multiplying it into a memory estimate overstates the loss. "
        "A ratio measured from allocated pools and this printed ceiling are different "
        "quantities; comparing them reads as a contradiction that is not there",
    ),
    "kv_cache.suggested_gib": Gloss(
        "The --kv-cache-memory the engine suggests when the utilization fraction cannot "
        "express what it needs.",
        "GiB",
        "the suggestion is derived from one profile pass; a suggestion quoted in an issue "
        "is that run's number, not a property of the model",
    ),
    "kv_cache.backend_block_size": Gloss(
        "The block size a single backend was told to use (`Setting kv cache block size to "
        "N for <backend> backend`), printed per worker when the engine sizes caches "
        "unevenly -- on a GLM MoE-DSA model (#47934) the backend is DEEPSEEK_V32_INDEXER.",
        "tokens per block, plus the backend it was set for",
        "this is not the attention page size, so it does not follow from kv_cache.tokens "
        "or kv_cache.dtype, and on a multi-backend model two runs can agree on every other "
        "KV row while differing here; a block-size change moves memory and latency "
        "together, so reading it as a throughput-only difference is wrong",
    ),
    "rope": Gloss(
        "What the engine did with the model's rope config: `rope.ignored_keys` lists the "
        "rope_parameters this transformers build dropped when it read the config "
        "('[transformers] Unrecognized keys in `rope_parameters` ...').",
        "a list of config keys, plus the rope_type they were dropped from",
        "the server does not fail on this line, so a run that prints it still serves: it "
        "means part of the rope setup (mrope sections, for instance) was not applied, and "
        "a diff between a run with these keys and one without is a diff in model "
        "behaviour, not in a warning's verbosity",
    ),
    "cache": Gloss(
        "Request-level cache behaviour: prefix caching, radix tree, chunked prefill. "
        "These change what the server does, not what it allocated.",
        "a label, or a size",
        "a disabled prefix cache usually costs throughput, not correctness, so it can "
        "hide in a diff that only looks at latency",
    ),
    "mamba": Gloss(
        "State cache for hybrid/Mamba models: its size, and the effective size after the "
        "scheduler raised it to what the decode side needs.",
        "slots, GiB",
        "the effective size can differ per DP/TP/EP rank in one launch, and the cap it "
        "imposes on concurrency is a different key (sched.max_running_requests)",
    ),
    # -- kernels ------------------------------------------------------------------
    "backend": Gloss(
        "Which kernel the build chose for each job -- attention, MoE, linear, all-reduce, "
        "sampling -- and, in backend.candidates, the set it would have considered.",
        "backend names",
        "a chosen backend that did not change can still sit on a list that shrank; that is "
        "why candidates is a fact of its own",
    ),
    "attn": Gloss(
        "The attention backend as the platform printed it when the usual `Using X attention "
        "backend` line never appears (CPU builds); the value is the enum's short name.",
        "backend name",
        "here `default` means no flag won and the platform default did, which is not the "
        "same as an explicitly configured backend",
    ),
    "backend.attention": Gloss(
        "The attention backend the engine selected after its own checks, which is not "
        "always the one the flag asked for (backend.attention_forced says when it was "
        "overridden).",
        "backend name",
        "FlashInfer and FlashAttention are different kernel sets for the same command "
        "line, so this key is the one to read before comparing tokens/s",
    ),
    "backend.moe": Gloss(
        "The MoE backend chosen, with the quantization it runs in when the log names it "
        "(e.g. VLLM_CUTLASS (NvFp4)).",
        "backend name",
        "the same name over a different quantization is a different kernel -- read the "
        "parenthesised part",
    ),
    "moe": Gloss(
        "MoE configuration the engine settled on.",
        "a label",
        "an absent MoE config is not a bug on a dense model; it only matters when the "
        "architecture has experts",
    ),
    "compile": Gloss(
        "torch.compile / inductor on the backbone: backend, ranges compiled, fusions "
        "enabled, seconds spent, and why a recompile happened.",
        "seconds, token ranges",
        "compile.total_s hides which phase grew; compile.dynamo_s, graph_s and warmup_s "
        "split it",
    ),
    "cuda_graph": Gloss(
        "CUDA graph capture: mode, how many graphs, seconds and GiB spent, and the pool "
        "they reserve; cuda_graph.profiling says whether the profile pass includes them, and "
        "cuda_graph.breakable says which capture path ran (0.34's breakable graph or not).",
        "count, seconds, GiB",
        "capture time is startup time and pool GiB is memory the cache cannot use; two "
        "runs can differ in both and only one of them is a regression",
    ),
    "parallel": Gloss(
        "The parallel layout the process actually runs: TP, PP, DP, world size, the roles "
        "assigned to ranks, and whether TP exceeds the GPUs present.",
        "counts",
        "TP in this block is what ran; arg.tensor_parallel_size is what was asked and can "
        "differ when the engine re-plans",
    ),
    "spec": Gloss(
        "Speculative decoding specifics: draft length, MTP layer reuse and whether the "
        "draft shares embedding/lm_head weights with the target.",
        "tokens, a label",
        "sharing weights changes memory and numerics; a spec diff that only compares "
        "acceptance rates is missing it",
    ),
    "sampling": Gloss(
        "Sampling kernel and overrides: which top-k/top-p implementation ran, whether it "
        "fell back, and which request settings were overridden by spec decoding.",
        "backend names, settings",
        "a silent fallback to the torch kernel is slower, not wrong -- it shows here and "
        "nowhere in the flags",
    ),
    "kernel": Gloss(
        "Kernel-level choices and events: JIT during inference, FlashInfer autotune, and "
        "the final IR op priority per fused operator.",
        "a label or an op name",
        "kernel.ir_op.* is the priority list after platform defaults, so a diff there is "
        "a change in which fused op wins, not in what you asked for",
    ),
    "kernel.triton_disabled": Gloss(
        "Why Triton was switched off: this build's Triton wheel has no CPU backend "
        "('Triton is installed, but doesn't include CPU backend. Disabling Triton.').",
        "a reason, not a flag",
        "install-triton is on in the flags and still false here: the wheel, not the "
        "configuration, decided it, so reading this as a user setting sends the next reader "
        "looking at the wrong place",
    ),
    "kernel.tilelang_jit": Gloss(
        "The fused kernels TileLang compiled from source at startup, one value per kernel "
        "('TileLang begins to compile kernel `mhc_pre_big_fuse_with_norm`').",
        "kernel names",
        "the set is a cache fact, not a capability: a first run on a box lists kernels that "
        "every later run loads from disk, so two runs differing here are the same build with "
        "a colder cache",
    ),
    "kernel.cuda_error": Gloss(
        "The CUDA fault itself, in either spelling a failing worker prints: 'CUDA error "
        "(cudaErrorIllegalAddress): …' or 'torch.AcceleratorError: CUDA error: an illegal "
        "memory access was encountered'.",
        "an error message",
        "the advice block beneath it ('Search for `cudaErrorIllegalAddress` …', "
        "CUDA_LAUNCH_BLOCKING=1, `TORCH_USE_CUDA_DSA`) is the same four lines on every such "
        "paste and is read as noise, so this line is the only one that says which fault it was",
    ),
    "kernel.flashinfer_allreduce": Gloss(
        "Whether FlashInfer's all-reduce workspace was built at startup, and what stopped it: "
        "`Failed to initialize FlashInfer All Reduce workspace: Ninja build failed`, the linker "
        "line inside that build (`ld: cannot find -lcudart`), or the norm-fusion workspace "
        "failing on a backend.",
        "a build outcome",
        "the flags still say flashinfer all-reduce is on: the fallback happens silently, so this "
        "key is the only place a run that lost the fused path is visible -- compare it against "
        "`backend.allreduce_flashinfer`, which only records what was selected",
    ),
    "kernel.dsa_indexer": Gloss(
        "Which decode path the DSA (DeepSeek sparse attention) indexer took, and the two switches "
        "behind it: `use_flattening=True (next_n=8, use_fp4_indexer_cache=False)`.",
        "booleans and a next_n",
        "`use_flattening` changes which kernel runs for the same flags, so two runs differing "
        "here are not comparable on decode latency; `next_n` is how many speculative positions "
        "the path was planned for, not what was served",
    ),
    "hccl.kernel_submit": Gloss(
        "The Ascend kernel-launch failure at its source: the submit call's return code "
        "(`retCode=0x7180003`) and the host-argument launch's reason (`hccl other error`, acl "
        "status 507001).",
        "a return code and a reason",
        "the return code is the Ascend-specific one, so it will not match a CUDA error name; "
        "`hccl other error` is a bucket, and the operator the device was inside is what narrows "
        "it (`hccl.device_error` / `hccl.dispatch_timeout`)",
    ),
    "transfer.ple_offload": Gloss(
        "How many PLE (per-layer embedding) layers this tp rank registered and which rank did it: "
        "`PleOffload: registered 1 PleOffloadLayer(s) (dp_rank=0, tp_rank=1, ipc_addr=ipc:///tmp/…)`.",
        "a layer count and a tp rank",
        "the IPC address carries a per-run UUID and is dropped; the count is per rank, so a "
        "run that registers on tp0 but not tp1 shows as one value rather than one finding",
    ),
    "ple.registration": Gloss(
        "The PLE-offload worker's registration line, reduced to the group it was built for: "
        "`Registrations complete (dp_size=1, tp_size=2, layers=['language_model…ple_embedding'])`.",
        "two sizes",
        "the layer list is model-specific and dropped; sizes here are the ple worker's own view, "
        "so they can disagree with `parallel.*` when the worker was constructed for a subgroup",
    ),
    "ple.busy_loop": Gloss(
        "A marker: the PLE-offload worker entered its busy loop (`Busy-loop started.`).",
        "a label",
        "a hung startup that never prints this never got a worker that could answer; the absence "
        "is the fact, and the line's clock says when the worker became ready to receive",
    ),
    "ple.ready": Gloss(
        "The ready line the engine-side TP worker prints once the PLE-offload worker has "
        "registered, with the layer count it received (`Worker ready - 1 PleOffloadLayer(s)`).",
        "a label and a layer count",
        "the speaker is the TP worker (`Worker_TP0_EP0 pid=356` in vllm#54559), not the "
        "`PleOffloadWorker pid=616` that logged the registrations — two processes, one claim, so "
        "read the pid before quoting it; it is printed before the engine's first broadcast wait, "
        "which separates 'no worker ever came up' from 'the worker is up and the engine still "
        "cannot reach it'",
    ),
    "dist.op_pairs": Gloss(
        "A p2p pairing dump: which local op number expects which peer op number "
        "(`rank 0: op 3020 paired with peer op 4000`).",
        "op numbers",
        "these are the communication op ids, not CUDA stream ids; a mismatched pairing is what "
        "the dump exists to expose, and a matching one says the send/recv table agrees",
    ),
    "kernel.custom_allreduce_graphs": Gloss(
        "How many captured CUDA graph addresses the custom all-reduce registered at startup "
        "(`Registering 0 cuda graph addresses`), once per worker.",
        "a count",
        "0 is an answer, not a missing line: with no captured graph the decode step takes the "
        "un-captured all-reduce path, which is a different latency profile",
    ),
    "serving.ignored_param": Gloss(
        "A request parameter the running model runner does not implement, in the line that also "
        "names the flag which would bring back one that does (`Model Runner V2 does not yet "
        "support the thinking_token_budget request parameter`).",
        "a parameter name and the runner that ignores it",
        "the request still succeeds -- the parameter is accepted and silently dropped, so a "
        "client's token budget does nothing; the flag named is a config change, not a fix",
    ),
    "dist.store_error": Gloss(
        "torch's TCPStore failing between ranks ('recvValue failed on SocketImpl(...): "
        "Connection reset by peer'), which is what the end of a run reads like after one "
        "worker died.",
        "the operation and the reason",
        "the socket numbers in the line change every run and are dropped; 'Connection reset by "
        "peer' here is a symptom of another rank exiting, not the cause",
    ),
    "hccl.dispatch_timeout": Gloss(
        "An Ascend collective HCCL gave up on: 'Process group work ALLGATHER, seq_num 3585936 "
        "dispatch timeout. device 3: the current working operator name is aclnnDynamicQuantV2' "
        "-- the collective that timed out plus the operator the device was actually inside.",
        "a collective and the operator it was stuck in",
        "the operator is the useful half: an all-gather timing out while the device sits in a "
        "quant kernel means the collective never launched, not that the link is slow; seq_num "
        "counts from process start, so it orders events but is not a time",
    ),
    "moe.deepep_timeout": Gloss(
        "DeepEP's watchdog firing on one rank and one stream: 'DeepEP timeout check failed: rank "
        "= 7, thread = 0, value = 1024)' -- printed once per waiting rank, so a stalled dispatch "
        "appears as a fan of these.",
        "ranks and streams",
        "which ranks are waiting matters more than how many lines there are: every rank waits "
        "when the peer never arrived, a subset waits when the others are already ahead",
    ),
    "hccl.device_error": Gloss(
        "What the Ascend device itself says stopped a stream: `notify wait timeout occurred "
        "during task execution, … timeout=204s` or `sqe error occurred during task execution`, "
        "with the chip and die it happened on.",
        "a fault kind, the chip/die, and the deadline for a notify wait",
        "the deadline is the useful number -- a notify wait that blew at 204s was configured to "
        "wait, so the peer is stuck rather than slow; an sqe error has no deadline because the "
        "submission never ran",
    ),
    "hccl.notify_wait": Gloss(
        "The host side of the same wait: `Waiting peer rank: 3; … taskType[Notify Wait], "
        "tag[ReduceScatter_group_name_…]` -- which rank was awaited and which collective's "
        "notify it was.",
        "a peer rank and a collective tag",
        "the tag is the diagnosis: a reduce-scatter notify that never fired means the collective "
        "did not complete, which is a different fault from a device that stopped responding",
    ),
    "compile.cached_range": Gloss(
        "The compile range torch.compile kept from, or read back out of, its own cache: "
        "'Cache the graph of compile range (0, 7) for later use' when it wrote one, "
        "'Directly load the compiled graph(s) for compile range (0, 7) from the cache, took "
        "0.4 s' when a later run hit it.",
        "token ranges",
        "a write and a read mean the same thing for a diff -- this range's graph exists -- so "
        "the two spellings are one fact; the seconds are left out because two runs of the "
        "same box differ in them",
    ),
    "jit": Gloss(
        "JIT behaviour inside the startup window: warmup seconds, and the mode used for "
        "compiles that happen during inference.",
        "seconds, mode name",
        "a JIT that runs during inference stalls requests instead of startup; that is why "
        "kernel.jit_during_inference exists separately",
    ),
    "quant": Gloss(
        "Quantization as the build reports it: checkpoint format, the kernel selected, and "
        "the per-layer choice when the log lists it.",
        "format and kernel names",
        "a quantized checkpoint that loads is not proof the fast kernel was used; "
        "quant.kernel.selected is",
    ),
    "gdn": Gloss(
        "Gated delta net kernels: which one is used for prefill and which for decode.",
        "kernel names",
        "the two are chosen separately, so a prefill speedup can leave decode untouched",
    ),
    "transfer": Gloss(
        "KV transfer between prefill and decode workers: staging buffers, their size and "
        "method, the custom memory pool, and the NIXL backend.",
        "count, MiB, backend name",
        "staging memory is reserved per worker; a transfer diff that ignores it compares "
        "throughput of two runs with different memory available for the cache",
    ),
    "transfer.connector": Gloss(
        "The KV connector the engine instantiated (`Creating v1 connector with name: "
        "OffloadingConnector`); with `transfer.offloading_spec` it says KV was moved out of "
        "GPU memory rather than only shared between workers.",
        "a connector class name",
        "a connector that loads is not a connector that was used: the line proves the engine "
        "built it, and offloading changes both memory and latency, so a run with it is not "
        "comparable on tokens or TPS to one without",
    ),
    "transfer.offloading_spec": Gloss(
        "The offloading implementation behind that connector (`Creating offloading spec with "
        "name: CPUOffloadingSpec`) — CPU host memory in vLLM 0.34, rather than a disk tier.",
        "a spec class name",
        "the spec does not say how much was offloaded: the amount is in the memory split, and "
        "reading this line as 'KV is on CPU now' overstates it",
    ),
    "transfer.kv_connector": Gloss(
        "The KV-transfer base class the engine built (`Initializing KVConnectorBase_V1. This API "
        "is experimental and subject to change`) — the line where vLLM itself calls the API "
        "unstable, so it is worth keeping in a diff.",
        "a base class name",
        "the base class is not the connector: naming a base says which API generation the code "
        "path uses, while the connector name says what runs on top of it",
    ),
    "transfer.register_error": Gloss(
        "A prefill worker that could not register itself with Mooncake's bootstrap server "
        "(`Error registering engine_id='…' dp_rank=0 tp_rank=1 pp_rank=1 addr='tcp://…' with "
        "bootstrap server:`), printed once per rank that tries.",
        "the ranks that failed",
        "the line ends at the colon -- the reason is on the next line, and a paste that stops "
        "there cannot say whether the store refused or the network did; what it does say is "
        "which ranks never joined",
    ),
    "transfer.use_mla": Gloss(
        "What Mooncake's connector registers a KV cache as: `use_mla: True` when the cache is "
        "the MLA (compressed latent) form, `False` for separate K/V.",
        "True or False",
        "the connector does not refuse a mismatch, so a False on an MLA model still starts; "
        "the line is the only place the transfer format is named",
    ),
    "pd": Gloss(
        "Prefill/decode disaggregation warmup, as a startup step.",
        "a label",
        "its cost lands in startup, before the first request, and no flag accounts for it",
    ),
    "nccl": Gloss(
        "The collective library: version, and any environment overrides that changed how "
        "it behaves.",
        "version, NAME=value",
        "overrides can come from the image rather than the command line, and they decide "
        "which algorithm NCCL picks",
    ),
    "triton": Gloss(
        "Triton driver/library versions as the log prints them.",
        "versions",
        "a mismatch here often shows up first as a compile failure, not as a wrong number",
    ),
    "uva_buffers": Gloss(
        "Whether Unified Virtual Addressing buffers could use pinned memory, and what the "
        "server fell back to.",
        "a label",
        "pinned memory affects host-to-device speed and can change startup timing while "
        "changing no flag",
    ),
    "ray": Gloss(
        "Ray's environment handling: which variable prefixes the workers inherit.",
        "prefixes",
        "a variable missing from this list is missing in the workers, even if the engine "
        "process has it",
    ),
    "cpu": Gloss(
        "CPU-side threading and affinity: torch threads, OMP threads, NUMA mode and "
        "membind, reserved cores, and the core ids bound.",
        "counts, ids",
        "torch_parallelism on a many-core box can be far above the useful number and cost "
        "startup time; it is a real fact, not a typo",
    ),
    "mm": Gloss(
        "Multimodal behaviour: whether the model is effectively text-only, whether the "
        "per-frame pixel cap is applied, the encoder cache budget, chunked mm input, "
        "prefix attention, and the multimodal warmup seconds.",
        "labels, tokens, seconds",
        "mm.text_only means every modality limit was 0, so the vision tower never ran -- "
        "the absence of every other mm.* fact is the evidence, not a reading gap",
    ),
    "torch": Gloss(
        "The CUDA allocator's own OOM report: which device, how much was requested, how "
        "much was free at that instant, the card's total, and torch.oom_holder_gib -- the "
        "GiB another process was holding.",
        "MiB, GiB",
        "oom_holder_gib is the answer to 'VRAM is enough, why did it die': on the A100 in "
        "vllm#54559 another process held 94.41 of 95.00 GiB",
    ),
    # -- serving surface ------------------------------------------------------------
    "arg": Gloss(
        "What the command line asked for. vLLM prints only non-default args, so an absent "
        "arg.X means 'default', not 'unset'; SGLang prints its whole server_args dict. "
        "args.source names the block the values came from.",
        "the flag's own unit",
        "asked is not used: enforce_eager, hybrid dtype rewrites and kv-cache sizing all "
        "override an arg, and the non-arg facts are where the used value lives",
    ),
    "args": Gloss(
        "Which block the args were read from and how complete it is.",
        "a label",
        "vLLM's block is a diff against defaults, SGLang's is the full set -- an arg "
        "comparison across engines is not symmetric",
    ),
    "server": Gloss(
        "The HTTP surface: the URL it binds, the command line it was started with, the "
        "tasks it advertises, and whether scale-out is enabled.",
        "URL, command, labels",
        "the number after `API server` in vLLM's line is a local rank in the DP group, "
        "not a port; the port is only in the URL",
    ),
    "serving": Gloss(
        "How the served endpoint formats content (chat template content format).",
        "a label",
        "it changes what the model receives for multimodal inputs, and no sampling flag "
        "records it",
    ),
    "api": Gloss(
        "Frontend behaviour: tool parser loaded, request fields the server accepted and "
        "then ignored, and chat-template ordering rules it rewrote.",
        "labels, a dict of ignored fields",
        "api.ignored_request_fields is the frontend telling you your request was not "
        "fully honoured; a benchmark that ignores it measures something else",
    ),
    "chat": Gloss(
        "Chat template warmup: whether the template compiled at startup and how long it "
        "took.",
        "a label, milliseconds",
        "a template that warms up here can still fail on a request shape the warmup did "
        "not cover",
    ),
    "plugins": Gloss(
        "Plugin registrations the server made: which name replaced which "
        "(`plugins.loaded: a -> b`).",
        "name pairs",
        "the arrow direction is `registered name -> implementation`, and a missing arrow "
        "is a plugin that never loaded",
    ),
    # -- scheduler and failure ------------------------------------------------------
    "scheduler": Gloss(
        "The scheduler's decisions: async scheduling on or off (and the reason), chunked "
        "prefill, and how it exited.",
        "labels",
        "async scheduling can be accepted from the flag and then disabled by the "
        "executor; scheduler.async_reason is why",
    ),
    "sched": Gloss(
        "Scheduler limits that were changed from what was configured: max scheduled "
        "tokens from spec settings, max running requests capped by a state cache.",
        "counts",
        "sched.max_running_requests carries the cache that caused the cap in its value, "
        "because the number alone reads like a configured limit",
    ),
    "shm": Gloss(
        "How long startup spent waiting for a free shared-memory broadcast block. Each line "
        "is one interval in which the engine found no block, so a count above zero is a "
        "worker not keeping up rather than a setting that is wrong.",
        "stalls (a count) and shm.broadcast_wait_s (the seconds those lines printed)",
        "the seconds are not the time from launch to ready, and they are not the intervals "
        "added up when the lines come from more than one process: the ranks wait at the same "
        "time, so four ranks printing 60 s each is one minute of a hung run. A run that "
        "prints them can still finish, and a run that never prints them can still be slow "
        "for a reason it does not name",
    ),
    "shm.broadcast_stalls": Gloss(
        "How many times the engine logged that it found no free shared-memory broadcast "
        "block. One line per interval it waited per process, so this is minutes of startup "
        "spent waiting rather than a count of failures.",
        "count of the lines the engine printed",
        "one line is one interval from one process, not one failure: six lines can be one "
        "worker stalled for six minutes or six ranks that waited one minute together, and "
        "the count alone says nothing about which rank stalled",
    ),
    "shm.broadcast_wait_s": Gloss(
        "The seconds those lines printed: the longest single process's waits when the lines "
        "carry process tags naming more than one process, the sum otherwise. It is how long "
        "a startup spent waiting for a broadcast block that never became free.",
        "seconds",
        "it is a floor, not the whole delay: the first block of waiting happens before the "
        "first line, and a run that hangs after the last line adds nothing. Without process "
        "tags it can only be the sum, which overstates a data-parallel group",
    ),
    "startup": Gloss(
        "How startup ended: ready, or failed and at which stage. startup.error is the "
        "exception text the server printed; startup.cause is a timeout raised around it.",
        "a label, exception text",
        "`stable` and `ready` are different claims: a failed run can still have printed "
        "every fact above it, so read this key first when the diff looks surprising",
    ),
    "startup.error": Gloss(
        "The exception as the server printed it, first line only.",
        "exception text",
        "a wrapper exception (worker init failed, ray task error) names the stage, not the "
        "cause; the cause is further down the same log",
    ),
    "after_ready": Gloss(
        "Errors printed after the server reported ready -- during serving or shutdown.",
        "exception text",
        "these say nothing about startup configuration, which is why they are kept apart "
        "from startup.error",
    ),
}

# The vocabulary itself: every key the bundled corpus produces. Kept here so `explain`
# can tell a key that exists but is only covered by its family from a typo -- the two
# used to look identical, and a typo answered with a family gloss reads as documented.
KNOWN_KEYS = frozenset((
    "after_ready.error",
    "api.chat_template_order",
    "api.ignored_request_fields",
    "api.tool_parser",
    "arg.backend.attention_arg",
    "arg.backend.sampling_arg",
    "arg.cuda_graph.disabled",
    "arg.dtype",
    "arg.gpu_memory_fraction",
    "arg.kv_cache_dtype",
    "arg.max_model_len",
    "arg.model",
    "arg.port",
    "arg.prefix_cache",
    "arg.tensor_parallel_size",
    "args.source",
    "attn.backend",
    "backend.allreduce_dispatch",
    "backend.allreduce_flashinfer",
    "backend.allreduce_fusion",
    "backend.allreduce_potential",
    "backend.allreduce_reason",
    "backend.attention",
    "backend.attention_forced",
    "backend.attention_mm",
    "backend.attention_vit",
    "backend.candidates",
    "backend.flash_attn_blocked",
    "backend.flash_attn_version",
    "backend.gdn_prefill",
    "backend.linear",
    "backend.linear_fallback",
    "backend.moe",
    "backend.moe_prepare_finalize",
    "backend.sampling_flashinfer",
    "cache.chunked_prefill",
    "cache.prefix",
    "cache.radix",
    "chat.template_warmup",
    "compile",
    "compile.artifacts",
    "compile.autotune_gemm",
    "compile.backend",
    "compile.cached_range",
    "compile.deep_gemm",
    "compile.deep_gemm_feature",
    "compile.dynamo_s",
    "compile.fusions",
    "compile.graph_s",
    "compile.inductor_disabled",
    "compile.range",
    "compile.recompile_reason",
    "compile.total_s",
    "compile.warmup_s",
    "cpu.core_ids",
    "cpu.numa_auto",
    "cpu.numa_membind",
    "cpu.numa_migrate",
    "cpu.omp_threads",
    "cpu.reserved_cpus",
    "cpu.set_num_threads",
    "cpu.threads_bind_mode",
    "cpu.torch_parallelism",
    "cpu.torch_threads",
    "cuda_graph",
    "cuda_graph.capture_gib",
    "cuda_graph.capture_s",
    "cuda_graph.captures",
    "cuda_graph.breakable",
    "cuda_graph.mode",
    "cuda_graph.pool_gib",
    "cuda_graph.profiling",
    "engine",
    "dist.op_pairs",
    "dist.store_error",
    "engine.git_sha",
    "engine.init_s",
    "engine.platform",
    "engine.version",
    "env.cuda_driver",
    "env.hip",
    "hccl.device_error",
    "hccl.dispatch_timeout",
    "hccl.kernel_submit",
    "hccl.notify_wait",
    "env.lib.flashinfer_cubin",
    "env.lib.flashinfer_jit_cache",
    "env.lib.interegular",
    "env.lib.modelscope",
    "env.lib.outlines",
    "env.lib.torchao",
    "env.nvcc",
    "env.os",
    "env.pip.flashinfer-python",
    "env.pip.numpy",
    "env.pip.sglang-kernel",
    "env.pip.torch",
    "env.pip.transformers",
    "env.pip.triton",
    "env.python",
    "env.rocm",
    "env.torch",
    "env.torch_rocm",
    "env.ulimit.soft",
    "env.var.CUBLASMP_VERSION",
    "env.var.CUBLAS_VERSION",
    "env.var.CUDA_ARCH_LIST",
    "env.var.CUDA_CACHE_DISABLE",
    "env.var.CUDA_COMPONENT_LIST",
    "env.var.CUDA_DRIVER_VERSION",
    "env.var.CUDA_HOME",
    "env.var.CUDA_MPS_LOG_DIRECTORY",
    "env.var.CUDA_MPS_PIPE_DIRECTORY",
    "env.var.CUDA_VERSION",
    "env.var.CUDNN_FRONTEND_VERSION",
    "env.var.CUDNN_HOME",
    "env.var.CUDNN_VERSION",
    "env.var.I_MPI_HYDRA_BOOTSTRAP",
    "env.var.I_MPI_HYDRA_BOOTSTRAP_EXEC_EXTRA_ARGS",
    "env.var.LD_LIBRARY_PATH",
    "env.var.MAX_JOBS",
    "env.var.MKL_NUM_THREADS",
    "env.var.NCCL_IB_DISABLE",
    "env.var.NCCL_IB_GID_INDEX",
    "env.var.NCCL_IB_HCA",
    "env.var.NCCL_IB_QPS_PER_CONNECTION",
    "env.var.NCCL_IB_SL",
    "env.var.NCCL_IB_TC",
    "env.var.NCCL_IB_TIMEOUT",
    "env.var.NCCL_MIN_NCHANNELS",
    "env.var.NCCL_NET_GDR_LEVEL",
    "env.var.NCCL_NVLINK_UTIL_CENTRIC_SCHED_ENABLE",
    "env.var.NCCL_SOCKET_IFNAME",
    "env.var.NCCL_VERSION",
    "env.var.NVIDIA_CTK_LIBCUDA_DIR",
    "env.var.NVIDIA_DRIVER_CAPABILITIES",
    "env.var.NVIDIA_GDRCOPY",
    "env.var.NVIDIA_PRODUCT_NAME",
    "env.var.NVIDIA_REQUIRE_CUDA",
    "env.var.OMP_NUM_THREADS",
    "env.var.PYTORCH_NVML_BASED_CUDA_CHECK",
    "env.var.PYTORCH_ROCM_ARCH",
    "env.var.PYTORCH_TRITON_VERSION",
    "env.var.PYTORCH_VERSION",
    "env.var.TORCHINDUCTOR_CACHE_DIR",
    "env.var.TORCHINDUCTOR_COMPILE_THREADS",
    "env.var.TORCH_CUDA_ARCH_LIST",
    "env.var.VLLM_BUILD_COMMIT",
    "env.var.VLLM_BUILD_PIPELINE",
    "env.var.VLLM_BUILD_URL",
    "env.var.VLLM_CPU_KVCACHE_SPACE",
    "env.var.VLLM_ENABLE_CUDA_COMPATIBILITY",
    "env.var.VLLM_FLASHINFER_AUTOTUNE_CACHE_DIR",
    "env.var.VLLM_IMAGE_TAG",
    "env.var.VLLM_PLUGINS",
    "env.var.VLLM_SERVER_DEV_MODE",
    "env.var.VLLM_USAGE_SOURCE",
    "env.var.VLLM_USE_DEEP_GEMM",
    "env.var.VLLM_USE_FLASHINFER_SAMPLER",
    "env.var.VLLM_WORKER_MULTIPROC_METHOD",
    "env.var.ZE_AFFINITY_MASK",
    "gdn.decode_kernel",
    "gdn.prefill_kernel",
    "gpu.bf16_support",
    "gpu.budget_gib",
    "gpu.compute_capability",
    "gpu.consumed_gib",
    "gpu.cudagraph_gib",
    "gpu.free_gib",
    "gpu.model",
    "gpu.peak_activation_gib",
    "gpu.total_gib",
    "gpu.utilization",
    "gpu.utilization_effective",
    "gpu.utilization_to_match_kv_cache",
    "jit.monitor_mode",
    "jit.warmup_s",
    "kernel.flashinfer_autotune",
    "kernel.cuda_error",
    "kernel.dsa_indexer",
    "kernel.flashinfer_allreduce",
    "kernel.custom_allreduce_graphs",
    "kernel.ir_op.fused_add_rms_norm",
    "kernel.ir_op.gelu_and_mul_sparse",
    "kernel.ir_op.rms_norm",
    "kernel.jit_during_inference",
    "kernel.tilelang_jit",
    "kernel.triton_disabled",
    "kv_cache.attention_block_size",
    "kv_cache.backend_block_size",
    "kv_cache.cpu_node",
    "kv_cache.dtype",
    "kv_cache.fp8_scaling",
    "kv_cache.group_sizes",
    "kv_cache.layout",
    "kv_cache.lcm_block_sizes",
    "kv_cache.mamba_mode",
    "kv_cache.mamba_page_pad",
    "kv_cache.mamba_ssm_dtype",
    "kv_cache.available_gib",
    "kv_cache.max_concurrency",
    "kv_cache.max_seq_len",
    "kv_cache.memory_gib",
    "kv_cache.needed_gib",
    "kv_cache.non_kv_gib",
    "kv_cache.padding_layers",
    "kv_cache.padding_waste",
    "kv_cache.requested_gib",
    "kv_cache.suggested_bytes",
    "kv_cache.suggested_gib",
    "kv_cache.tokens",
    "mamba.cache_size",
    "mamba.effective_size",
    "mamba.state_gib",
    "mm.chunked_input",
    "mm.encoder_cache",
    "mm.pixel_cap",
    "mm.prefix_attention",
    "mm.text_only",
    "mm.warmup_s",
    "model.architecture",
    "model.cast",
    "model.max_len",
    "model.max_len_fit",
    "model.tasks",
    "model_init.seconds",
    "model_loading.gib",
    "model_loading.seconds",
    "model_runner",
    "moe.config",
    "moe.deepep_timeout",
    "nccl.env_overrides",
    "nccl.version",
    "parallel.dp",
    "parallel.dp_leader",
    "parallel.dp_sync_nccl",
    "parallel.pp",
    "parallel.roles",
    "parallel.tp",
    "parallel.tp_exceeds_gpus",
    "parallel.world_size",
    "ple.busy_loop",
    "ple.ready",
    "ple.registration",
    "pd.warmup",
    "plugins.loaded",
    "quant.checkpoint_format",
    "quant.kernel.config",
    "quant.kernel.nvfp4",
    "quant.kernel.selected",
    "ray.env_prefixes",
    "rope.ignored_keys",
    "sampling.ignored_with_spec",
    "sampling.overridden",
    "sampling.topk_topp_backend",
    "sampling.topk_topp_fallback",
    "sched.max_num_scheduled_tokens",
    "sched.max_running_requests",
    "scheduler.async",
    "scheduler.async_reason",
    "scheduler.chunked_prefill",
    "scheduler.exit",
    "server.bind",
    "server.command",
    "server.scale_out",
    "server.tasks",
    "server.url",
    "serving.chat_template_content_format",
    "serving.ignored_param",
    "shm.broadcast_stalls",
    "shm.broadcast_wait_s",
    "spec.mtp_forward_repeat",
    "spec.mtp_weights_shared",
    "startup",
    "startup.cause",
    "startup.error",
    "torch.oom_device",
    "torch.oom_free_mib",
    "torch.oom_holder_gib",
    "torch.oom_requested_mib",
    "torch.oom_total_gib",
    "transfer.connector",
    "transfer.custom_mem_pool",
    "transfer.kv_connector",
    "transfer.nixl_backend",
    "transfer.offloading_spec",
    "transfer.ple_offload",
    "transfer.register_error",
    "transfer.staging_buffer_mib",
    "transfer.staging_buffers",
    "transfer.staging_method",
    "transfer.staging_total_mib",
    "transfer.use_mla",
    "triton.drivers",
    "uva_buffers",
    "weights.available_ram_gib",
    "weights.cache",
    "weights.checkpoint_gib",
    "weights.download_s",
    "weights.dtype",
    "weights.filesystem",
    "weights.format",
    "weights.load_s",
    "weights.model",
    "weights.prefetch",
))

_FAMILY_ORDER = sorted(k for k in GLOSSARY if "." not in k)


def lookup(key: str):
    """Return (matched key or family, Gloss) for `key`, longest prefix first."""
    parts = key.split(".")
    for n in range(len(parts), 0, -1):
        candidate = ".".join(parts[:n])
        if candidate in GLOSSARY:
            return candidate, GLOSSARY[candidate]
    return None, None


def families():
    """The family-level entries, for the bare `explain` listing."""
    return [(k, GLOSSARY[k]) for k in _FAMILY_ORDER if k in GLOSSARY]
