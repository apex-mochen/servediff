# servediff（中文说明）

**一份启动日志进去，server 实际跑的数值出来。** `servediff` 把 vLLM / SGLang 启动日志读成一条条有名字的 fact（`kv_cache.tokens`、`gpu.utilization_effective`、`backend.moe`）；再读第二份，「参数一样，server 却不一样」就变成一张哪里变了的表。

![servediff demo：vllm#47047 的两份摘录日志，参数相同，MoE backend 从 VLLM_CUTLASS 变成 MARLIN](https://raw.githubusercontent.com/apex-mochen/servediff/main/assets/demo.svg)

上面就是 `servediff demo` 在包内自带两份日志上的真实输出：参数相同，container 的 MoE backend 从 `VLLM_CUTLASS` 变成了 `MARLIN`。不需要你手上有任何日志就能看到。

benchmark 结果文件只记录客户端。升级之后，server 可能会悄悄换掉 MoE 或 attention backend、改变 CUDA graph 的捕获方式、走另一条回退路径，或者底下的 torch / triton / flashinfer 版本已经不同。现在要发现这些，只能人工读启动日志、逐个 bisect。servediff 替你把日志读一遍。

- **适合谁**：比较两次 vLLM / SGLang 运行的人，比如升级前后、改了某个参数、换了机器。
- **读什么**：server 的启动日志；也可以读一份 server Python 环境的快照。离线运行，不需要 GPU，没有任何依赖。
- **不做什么**：不判断性能变化是哪一项造成的，那仍然需要 A/B 实验。它告诉你该 A/B 哪几项。

本页是简介，逐条事实与完整命令表以英文 [README.md](https://github.com/apex-mochen/servediff/blob/main/README.md) 为准；每篇写up 的渲染版在 <https://apex-mochen.github.io/servediff/>。
CPU-only 机器上「htop 只有两个核在跑」的这个场景，见 [writeups/vllm-cpu-384-threads.md](https://github.com/apex-mochen/servediff/blob/main/writeups/vllm-cpu-384-threads.md)（22 行日志读出 21 条事实，95 核已绑定）。

## 它替别人读过的日志

下面每一份都是公开 bug 报告里贴出的启动日志，答案本来就在那份粘贴里。每篇写up 都带行号。

- **`CUDA out of memory`，而显卡看着是空的**：失败行里有三个数字、两种「free」，抢占显存的进程在其中一种里。[写up](https://apex-mochen.github.io/servediff/cuda-oom-holder.html)
- **同样参数，0.28 在 WSL 上起不来、0.30 能起**：差别是 `UVA is not available` 在新版本里只是警告。[写up](https://apex-mochen.github.io/servediff/wsl-uva-028-vs-030.html)
- **384 线程机器上「只有两个核在忙」**：22 行日志读出 21 条事实，95 个核绑给了这个 rank。[写up](https://apex-mochen.github.io/servediff/vllm-cpu-384-threads.html)
- **投机解码悄悄忽略 `min_p` 与 `logit_bias`**：警告每个进程一行，触发它的参数印在别处。[写up](https://apex-mochen.github.io/servediff/spec-decode-overrides.html)
- **一份「启动花了 50 分钟」的日志**（[vllm#67598](https://github.com/vllm-project/vllm/issues/67598)）：49 条 `No available shared memory broadcast block found in 60 seconds` 合起来是 2 940 秒等待，权重只花了 3.99 秒 —— 时间全在等。

## 一分钟试用（不需要 GPU）

```bash
pip install servediff
servediff demo
```

`demo` 直接 diff 包内自带的两份摘录日志，不需要你先找到日志。它返回 `1`，因为这两份日志确实有差异 —— 那是结果，不是失败。

**手上已经有一份日志？** 那条路径更短，而且不需要第二份日志就能开始：

```bash
servediff show serve.log
```

`show` 把这份日志里带的行号一条条打出来，读到东西就返回 `0`。第二份日志是后面的事，不是前提条件。

同一对日志，从仓库里跑：

```bash
git clone https://github.com/apex-mochen/servediff && cd servediff
pip install .
servediff diff examples/issue-excerpts/vllm-47047-v0.23-default.log examples/issue-excerpts/vllm-47047-v0.23-marlin.log
```

差异落在 MoE backend：从 `VLLM_CUTLASS (NvFp4)` 变为 `MARLIN (NvFp4)`。这正是 [vllm#47047](https://github.com/vllm-project/vllm/issues/47047) 的报告者在 v0.21 → v0.23 吞吐下降后，靠人工找出来的差异。

这个项目所依赖的那个测量结果——九十九份启动日志，多数是从公开 issue 里复制来的摘录，没有一行是解析器读不了的——在仓库里是一条命令，每份日志一行结论：

```bash
servediff audit tests/fixtures      # 给目录就审计里面所有 *.log
```

这份语料正是规则写作时面对的那批，所以它总能被调到通过。真正说明问题的是规则从没见过的输出：`tests/fixtures/held-out-2026-10/`（八份粘贴）、`tests/fixtures/held-out-2026-11/`（五份）与 `tests/fixtures/held-out-2026-11b/`（十七份），三份都直接从 vLLM 与 SGLang 的 issue 里取来，issue 号写在同目录的 `PROVENANCE.md` 里。


前面还会打印两行 `note:`：这份摘录里没有 rank 行，工具无法判断它是不是多卡运行，所以它直接说明「此处无法判定」，而不是让你把沉默读成「没变」。这是输出的一部分，不是噪声。

从 PyPI 安装（`pip install servediff`）。另有一个同名但无关的工具放在第三方 Homebrew tap 里，`pip` 装到的这个才是本项目。

## 用你自己的日志

**手上已经有一份日志** —— 从 issue 里复制来的，或者上周那次运行留在磁盘上的 —— 从这里开始，
什么都不用先 capture：

```bash
servediff show serve.log                      # 这一次运行实际用了什么
servediff show serve.log --json > facts.json  # 记下来，之后可以用它当基线做门禁
servediff diff today.log --against facts.json
```

`show` 不需要第二份日志，也不需要 GPU；对比是第二步，等你有了可比的东西之后再做。两份 facts
文件也能直接比：`servediff diff 旧.json 新.json`。多机分别记下各自的启动、谁都不用保留那两份
40 KB 日志 —— 就是这个形式让两台机器之间的差异看得见。行、退出码都和两份日志对比一样，只有
`--raw-args` 会被拒，因为 facts 文件不记命令行。

**故障还在前面** —— 你正要升级，或者必须复现出来 —— `capture` 会跑起 server、把输出同时转存，
并在启动**之前**拍下环境快照，于是两次运行天然可对比：

```bash
# 升级前，用你实际在用的参数
servediff capture -o before.log -- python -m vllm.entrypoints.openai.api_server --model <model> ...
# server 起来之后按 Ctrl-C：启动阶段的日志已经写进 before.log 了
servediff capture -o after.log -- <同一条命令>
servediff diff before.log after.log                      # server 到底哪里不一样
servediff diff before.log.env.json after.log.env.json    # 包、GPU 与环境变量漂移
```

Ctrl-C 会停掉 server、保留日志、退出码 `130`；server 自己结束时则透传它的退出码，所以放在
检查退出码的脚本里是安全的。命令里带 python 启动器时，快照的就是那个解释器；像 `vllm serve`
这种入口脚本，用 `--python <server 的 python>` 指明。

两条约定用来防止「耗时」变成噪声：数值型的差异会带上幅度，`changed  +45.0%`——只说 changed 的话，
4% 和 400% 看起来一模一样；而每个 worker 都会各打一遍的测量值只读一次，取最低 rank（8 卡机器上
`Model loading took …` 会打 8 遍、8 个略微不同的数，那点差别是卡间抖动，不是你两次运行之间的变化）。

## 子命令与退出码

| 子命令 | 读什么 | 退出码 |
|---|---|---|
| `servediff show <log>` | 一份启动日志（`-` 表示读 stdin），输出它打印出来的每条 fact 及其行号；`--json` | `0` 读到了；`2` 路径读不了，或一行都认不出来 |
| `servediff diff <a> <b>` | 两份启动日志、两份 `servediff env` 快照，或两份 `show --json` 记下的 facts 文件；`--json` / `--markdown` / `--all` / `--raw-args` / `--skip-absent` / `--only MATCH`（可重复；按事实名做前缀或子串匹配，忽略 `_` / `-`）/ `--why`（把每条变了的键按 `explain` 的同一张表解释一遍；配 `--markdown` 时成为报告里的一节）；`servediff diff <log> --against facts.json` 用 `show --json` 记下的事实当作基线；把日志换成目录则一次门禁目录里所有 `*.log`（每份一行） | `0` 一致；`1` 至少有一处不同；`2` 用法错误、路径读不了、那个文件不是 facts 基线、某个 `--only` 匹配一条事实都没匹配到、只给一份日志而没有可比的东西，或一份日志配一份快照 |
| `servediff series <a> <b> <c> ...` | 三份及以上日志，按你给的顺序排列成列，每条 fact 一行；`--json` / `--markdown` / `--all` / `--raw-args` / `--why`。和 `diff` 一样，server 报过 `ready` 之后的报错（关机时的 traceback）不算配置差异，只在摘要下面报出被排除的条数，`--all` 列出它们但不动计数与退出码；三份日志来自不同版本时先给一句 `note: versions differ: …`（`--json` 的 `notes` 与 `--markdown` 同一句），因为只有某一列才有的行，多半是那个版本开始或不再打印的行，不是两次运行之间改掉的配置 | `0` 各份全同；`1` 有 fact 不同；`2` 少于三份 |
| `servediff env [--python P] [-o snap.json]` | 该解释器的包、GPU 信息，以及名字以 `VLLM_` / `SGLANG_` / `SGL_` / `CUDA_` / `NCCL_` / `TORCH_` / `PYTORCH_` / `FLASHINFER_` / `TRITON_` 开头的环境变量和 `HF_HUB_OFFLINE` / `TRANSFORMERS_OFFLINE`；看起来像密钥的名字一律写成 `<redacted>` | `0` 已写出；`2` 快照失败，或那个路径写不进去 |
| `servediff capture [-o run.log] -- <启动命令>` | 跑起 server、把日志同时输出到终端和文件，并在启动**之前**写出 `<out>.env.json`。命令里自带 python 启动器时（`capture -- python -m vllm...`），快照的就是那个解释器；否则用 `--python` 指到 server 所在的环境 | server 自己的退出码；路径写不进去或命令起不来时是 `2` |
| `servediff explain <key>` | 解释一条 fact 名字的含意、单位，以及它**没**告诉你的事（例如 `kv_cache.max_concurrency` 除的是那句话里的 token 数，不是你的请求长度）；只给族名（`kv_cache`）则连族一起讲；`--json` | `0` 有出处；`2` 这个键任何日志都不会产生 |
| `servediff demo` | 用包内自带的 vllm#47047 摘录跑一次 diff，不需要任何现成日志 | `1`（这两份日志确实有差异，那是结果） |
| `servediff audit <log|dir>...` | 列出没有任何规则读到的行，分成噪声（只报数量）和「值得看一眼」的形状（逐条列出）；给目录（或给多个路径）时按一个语料整体跑，每份日志一行结论；`--top N` / `--everything` / `--markdown` / `--json` / `--max-shapes N` / `--baseline JSON` / `--write-baseline JSON` | `0` 已读；`1` 值得看一眼的形状超过 `--max-shapes`（带 `--baseline` 时只算基线里没有的；一份读不出事实的文件永远记 1，空文件也会被点名成「empty」而不是「unread」）；`2` 读不了，或给的不是基线文件 |

`1` 只表示「输入不同」，不表示「出错」，所以 `servediff diff old.log new.log` 可以直接当 CI 门禁。`-` 至多出现一次：stdin 只能读一遍。

最常见的真实场景是「一次崩了、一次同样的参数能起来」。崩掉的那份日志提前结束，之后每条 fact 在它那侧都是 `<absent>`——0.28.0 对 0.30.0 这一对里 54 行差异有 51 行都是这一类，正好把解释结果的那几行埋掉。`servediff diff a.log b.log --skip-absent` 只保留两份日志都打印过的事实，也就是同一条代码路径上真正变了的东西，并明确报出它隐藏了多少行，而不是把它们悄悄算成「相同」（真实的 0.28/0.30 一对：54 差异 → 3 行 + 「51 行被隐藏」）。退出码仍是 `1`，`--json` 里三个数字永远对得上：`differences`（所有不相同的行）、`compared_both_sides`（**两边都打印过且确实不同**的行）、`hidden_absent`（其余，即一边从没打印过的那行）；加不加 `--skip-absent` 这三个数都一样，变的只是 `rows` 数组，所以脚本不会把更短的表当成更干净的结果。

把「崩掉的那次」和「能起来的那次」粘进同一个文件，会让日志里只有一条 `ready`，而等待行分布在它两侧。`show` 仍然数全部区间，但会说明它们各自属于哪一侧：例如「6 interval(s) with no free broadcast block, 360 s in total; 5 of them came after `startup` reported ready, so they belong to another run or a shutdown in the same file, not to this startup」——没有这句拆分，那段说明读起来就像一次并不存在的 55 分钟启动。

同一份文件里放了两次 run 时还有第三种读法：崩掉的那次和能起来的那次相隔几分钟重复同样的告警，此时 span 量的是两次 run 之间的间隔，而不是任何东西持续了多久。这类分组会打成 `split`，给出 run 的段数和单段最长跨度（例如上面那组广播等待是 `6x split ... span 3333 s in 3 runs, longest 180 s`）。只有当间隔同时满足 ≥300 s 且 ≥5 倍中位间隔时才切成一段，普通看门狗仍然保持 `regular`。

## 命令行说的，和实际跑的不是一回事

最不让人安心、也最值得有的一条事实是 `frontend.ignored_arg`：server 接受了这个 flag，然后把它丢了。`vllm#58580` 里那行命令带着 `--enable-auto-tool-choice` 和 `--structured-outputs-config`，Rust frontend 却打出 `argument 'enable_auto_tool_choice' currently has no effect in Rust frontend, ignoring` ——命令行读起来像配好了，实际上没有。`servediff` 把它记成一条事实，所以「两次运行只差哪些 flag 活下来」是一行，而不是要你自己在 80 行里翻出来；自 0.4.56 起它还在表下面把那句后果直接说出来，因为十八行里的一行仍可能被读成杂项：

```text
note: the command line named 1 flag(s) this frontend accepted and never applied (enable_auto_tool_choice): the run is not configured the way the command reads
```

`show` 打一次、`diff` 两侧各打一次（两侧都丢同一个 flag 时那对照是 `same`、退出码 `0`，note 就是在解释为什么这个「相同」不是你想要的那种相同），退出码不变。上面那行是在发布包上、对一份别人的真实日志（vllm#66989 的第 1 个 fenced block）实跑出来的输出，不是示意。没有 dropped flag 的日志不会打出这一行。

## 只要一份日志就能守

`diff` 要两份日志，但「上周验收时那份日志」没人会留在仓库里。`show --json` 已经把事实落到一个小文件（实测同一份日志：几 KB 到二十 KB，看它打印了多少条事实），缺的只是拿它当基线的入口：

```bash
servediff show accepted.log --json > facts.json          # 一次，提交进仓库
servediff diff run.log --against facts.json --skip-absent # 每次 CI，只要今天的日志
```

`--against` 的行、`<absent>` 语义、退出码都和两份日志的 diff 一样：`0` 没变，`1` 同一条代码路径上的事实变了，`2` 基线读不了——那是坏门禁，不是发现。facts 那一侧不会输出 absence note（事实文件说不出「这行为什么从没打印」），改成报「基线里有 N 条事实」。`show --json` 同时输出 `values`（无损列表），因为 `value` 在单值/多值之间会塌成标量或列表。

每行都红的门禁迟早被关掉：包版本每周都在动，而一次升级真正改变的是启动决策。`--only` 把比较收窄到你负责的那几项，并在输出里报出漏掉了多少条：

```bash
servediff diff run.log --against facts.json --skip-absent \
  --only backend. --only cuda_graph. --only parallel.
# 0：这几项没变，env.pip.* 怎么动都无所谓
# 2：某个模式一条事实都没匹配到——守着一个空集合不算通过
```

模式按事实名匹配，前缀或名字里任意位置都算，两侧都忽略 `_` 和 `-`，因为**你手里的词是日志里的那个词**，不是工具起的 fact 名：`--only all_reduce`、`--only all-reduce`、`--only allreduce` 都能命中 `backend.allreduce_dispatch`（这个 fact 名里根本没有连字符）。两条边界不变：零匹配仍 `2`；值不参与匹配，`--only FLASHINFER` 也 `2`——把门禁钉在值上，它就跟着这周打印什么而漂移。收窄之后，表上的 `note:` 也只谈你收窄到的那些事实，不再解释你没在比较的那几项为什么缺席。

CI 矩阵每一行都会产出一份日志，所以直接把目录交给 `diff`，不必跑六次——每份日志一行、一个退出码，红的那份点名：

```bash
servediff diff logs/ --against facts.json --skip-absent --only backend.
# logs/a.log   1 difference(s); 0 fact(s) identical  [backend.attention]
# logs/b.log   0 difference(s); 1 fact(s) identical
# 2 log(s): 1 differ from facts.json, 1 unchanged
```

目录里出现空文件或被截断的产物时是 exit `2`，不会被当成「没有差异」：一份什么都读不出来的门禁输入是坏了，不是干净。

## 真实案例：参数相同，vLLM 0.28.0 对 0.30.0

在一台 RTX 4060 Laptop（WSL2）上，两个版本用完全相同的参数启动：

- 0.28.0 默认配置**起不来**，报 `RuntimeError: UVA is not available`。
- 0.30.0 能起来，因为 pinned memory 不可用时会回退到 device memory。上游修复是 [vllm#56908](https://github.com/vllm-project/vllm/pull/56908)，v0.30.0 是第一个包含它的正式版。

servediff 会先给出"baseline 启动失败"的 warning 和根因，再列出两边的配置差异。完整输出见英文 README。

## 依赖版本：`servediff env`

```bash
servediff env --python /旧环境/bin/python -o old.json
servediff env --python /新环境/bin/python -o new.json
servediff diff old.json new.json
```

默认只显示和推理相关的包、GPU、引擎环境变量；其他包要加 `--all` 才列出。名字里含 `TOKEN`、`KEY`、`SECRET`、`PASSWORD` 等的环境变量，值一律替换成 `<redacted>`。快照和日志里有本机路径，分享之前请先检查。

## 边界

- 已测试：vllm#47047、#53472 里贴出的日志片段（v0.23、v0.26）；vLLM 0.28.0 / 0.30.0 的完整启动日志（单卡、WSL2）；vllm#48591 的真实 TP=8 启动日志（v0.23.1，每个 worker 一行 + role 分配）；vllm#45604 里 4×H200 的 TP4+EP 片段（v0.29.0，两个 all-reduce group）；sglang#4862 的 SGLang 启动日志（v0.4.4、TP=4、Qwen2.5-Omni-7B，`server_args=ServerArgs(...)` 这种关键字调用形式已解析，启动失败与根因错误已记录）。其中有一份不是片段、而是真实跑出来的日志：单卡 RTX 4060 Laptop（8 GB，WSL2）上的 vLLM 0.33.0、Qwen2.5-0.5B，由 `capture` 写入——服务确实响应了 `/health` 和一个生成请求，Ctrl-C 退出 `130` 且日志保留，同一条命令的两份环境快照 diff 出来正好就是决定「起不来 / 起得来」的那两个变量。ROCm 侧也覆盖了一份：vllm#65034 里公开贴出的 `collect_env`（vLLM 0.29.1.dev、AMD Radeon AI PRO R9700、torch 2.13+rocm10.1），它的 180 行环境块现在给出的是版本事实、而不是 175 个「值得看一眼」。NVIDIA 侧和第二个引擎也补齐了：生产镜像的 `collect_env`（vllm#63505，vLLM 0.32.0、CUDA 13.0）、八卡 MI355X 的块（vllm#65611）、gVisor 下的运行（vllm#65250），改之前分别是 45 / 61 / 51 个「值得看一眼」，现在都是零；六份 SGLang 报告（sglang#41654、#42684、#43741、#46756、#48502、#49206）则暴露出两类漏读——包住时间的方括号，和 SGLang 自己那套 `name: value` 环境 dump；这六份现在是 fixture（`tests/fixtures/sglang-2026-10/`，`PROVENANCE.md` 写明每个文件取自哪几个 code block），按完整正文重组后还多出 8 个形状，现在读成 `mamba.cache_size`、`mamba.state_gib`、`sched.max_running_requests`（你设的并发不是实际并发）、`mamba.effective_size`（同一次启动里每个 DP/TP/EP rank 的答案不同）、`pd.warmup`、`scheduler.exit`、`kv_cache.fp8_scaling`，六份同样审计到零。再往后是两套新机器：一台 GB200 NVL 节点（vllm#66192，aarch64、SM100）和一台 RTX PRO 6000 Blackwell（vllm#66193），改之前分别有 9 / 13 个「值得看一眼」，全是机器拓扑（InfiniBand 的 `NIC0: mlx5_0` 网格与 `NIC Legend:`），以及一个空的 `gpu.model`。并行配置与 all-reduce 规则是在真实 TP>1 日志上核对的；完整日志里的 MoE 模型、0.4.4–0.5.20 之外的 SGLang 版本、Intel GPU 与其他引擎尚未验证。
- 解析是基于日志文本的正则匹配，跨版本会变。识别不到的行显示为 `<absent>`，不会显示成错误的值；发现漏识别的行请提 issue，并附上 `servediff audit run1.log` 的输出——它把没被规则读的行分成两类：噪声（路由表、banner、deprecation、进度条、access log，只报数量）和「值得看一眼」的形状（这些才列出来）。170 行真实 vLLM 启动日志的实际结果是 64 行未读、全是噪声、「值得看一眼」的形状为零（并且有测试把这条守住：哪天某个版本打印了工具读不懂的配置行，测试就会失败并点名那个形状），要粘贴的东西很短；崩掉的那份日志是另一种常见情形，它的 traceback 每一帧都是「没有规则读的行」，所以一份 151 行的崩溃启动日志曾经报出 146 个「值得看一眼」。现在噪声判定会在剥掉 `(EngineCore pid=…) ERROR … [core.py:…]` 前缀之后再匹配消息本体，栈帧、`^^^` 标记、`[shutdown]` 日志、logging-error dump 都算噪声，原先剩下的几行也都成了事实：`Casting torch.bfloat16 to torch.float32`（`model.cast`，没有任何参数会记录这种静默的精度变化）、输出处理失败（`startup: failed (output handler)`）、已安装但导入失败的可选 kernel 库（`kernel.module_missing` / `kernel.missing_lib`）。五份全量日志现在都是 `nothing worth a look`。换一套技术栈就会失效，这一点已经用真实日志验证过：vllm#65034 里贴出的 ROCm `collect_env` 块（176 行，AMD Radeon AI PRO R9700、torch 2.13+rocm10.1、vLLM 0.29.1.dev）一开始 175 行「值得看一眼」，现在这些行读成事实（`engine.version` / `engine.git_sha`、`env.torch`、`env.rocm`、`env.hip`、`env.os`、`gpu.model`、`env.pip.*`、`env.var.*`），机器清单与脚手架计入噪声，结果同样是 `nothing worth a look`。实测数字与「它不能证明什么」都写在 [writeups/audit-noise-real-logs.md](writeups/audit-noise-real-logs.md)。`servediff audit --markdown run1.log` 直接把它包成一段代码块，可以原样贴进 issue 表单。想把它当门禁用，加 `--max-shapes 20`：超过 20 个「值得看一眼」的形状就以 `1` 退出，也就是「这次升级后 server 开始打印工具还读不懂的配置」，比自己晚三个版本才发现要好。给流水线读则用 `servediff audit --json run1.log`：每份日志的 `unread` / `shapes` 计数、逐条形状与出现次数、以及总数 `shapes_worth_a_look` 和一份都读不出事实的文件清单 `logs_read_nothing`，门禁读字段而不是解析表格；这份清单里还要分清两种情况：满篇是工具不认识的行的粘贴，和一个字节都没有的空文件（后者另外出现在 `logs_empty` / `logs_empty_paths` 里），因为「解析器漏了」和「命令根本没写出东西」的修法不一样；工具自己写出的两份 JSON（`show --json` 的事实文件、`env` 快照）同样不是日志，`show` / `audit` 会点名说明它是什么而不是给它打分：单独传进去以 `2` 退出并给出真正接收它的命令，混在语料里则不计入统计、另列在 `skipped_not_logs` / `skipped_not_logs_paths`；`--json` 只换格式、不改退出码，且不能和 `--markdown` 同时用。门禁要长期活着，还得有基线：`servediff audit --write-baseline accepted.json run1.log` 记下这一次看到的形状，之后 `servediff audit --baseline accepted.json --max-shapes 0 run2.log` 只数基线里没有的形状。没有基线时，门禁会在 server 第一次打印工具读不懂的行之后永久变红——红着的门禁迟早被删掉，删掉之后就什么都不查了；有基线它回答的才是你真正关心的问题：这次升级有没有让 server 打印出新的、没人读的配置。基线里的形状仍然如实报成「未读」——它是被接受过一次，不是被读到。

本页对应的功能细节以英文 `README.md` 为准（新增的 `demo` / `audit` 子命令、`kernel.ir_op.*` 等事实都在那里逐条列出）。

许可证：Apache-2.0。
