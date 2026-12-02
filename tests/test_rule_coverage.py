"""Every rule in the table must match a line somewhere.

`servediff.cli.LINE_RULES` is 202 (pattern, emit) pairs. The corpus in `tests/fixtures`
exercises 186 of them; the remaining 16 were written for error messages no paste in that
corpus happens to contain. That is the failure mode a rule table has: a rule that never
fires looks exactly like a rule that works, it just answers "no fact" on every log, and no
command tells you which one it is.

`tools/rule_coverage.py` is the command that tells you. This file is the other half: a
synthetic line for each rule the corpus does not reach, so that "does this rule still
match anything at all" has an answer that does not depend on the next public log someone
pastes. The two halves are tied together by the last test here: the set of rules with no
corpus hits must equal the set this file has a line for. A new rule with neither a fixture
nor a line fails that test and names its position.
"""

import importlib.util
import sys
from pathlib import Path

from servediff import cli as servediff

ROOT = Path(__file__).resolve().parents[1]

_spec = importlib.util.spec_from_file_location("rule_coverage", ROOT / "tools" / "rule_coverage.py")
rule_coverage = importlib.util.module_from_spec(_spec)
sys.modules["rule_coverage"] = rule_coverage
_spec.loader.exec_module(rule_coverage)

# One line per rule the fixture corpus never reaches, with the fact keys that line must
# produce. Written from the messages the rules were built for, not from the regexes: a line
# that only satisfies the pattern but reads like nothing a server prints would not prove
# the rule works on a real one.
SYNTHETIC = {
    64: (
        "Memory after warmup: 3.52 GiB free, 11.80 GiB committed to the KV cache, "
        "0.75 GiB kept for transient activations; 910 KV cache blocks (4.10 GiB) fit within "
        "the requested 15.00 GiB. Torch may reserve up to 2.00 GiB",
        {
            "kv_cache.after_warmup_free_gib": 3.52,
            "kv_cache.committed_gib": 11.80,
            "kv_cache.transient_gib": 0.75,
        },
    ),
    66: (
        "(12.4 GiB KV cache is needed, which is larger than the available KV cache memory (11.9 GiB)",
        {"kv_cache.needed_gib": 12.4, "kv_cache.available_gib": 11.9},
    ),
    67: (
        "ValueError: the estimated maximum model length is 1184. Perhaps you can reduce "
        "the model length",
        {"model.max_len_fit": 1184},
    ),
    133: (
        "RuntimeError: We must use the `spawn` multiprocessing start method when running "
        "with more than one GPU",
        {"worker.mp_method": "spawn"},
    ),
    199: (
        "[2026-11-30 12:00:19] Capture cuda graph end. Time elapsed: 15.02 s. "
        "mem usage=0.72 GB. avail mem=17.61 GB.",
        {"cuda_graph.capture_s": 15.02},
    ),    158: (
        "Using Eagle3 auxiliary layers from config: 3",
        {"spec_decode.eagle_layers": "Eagle3: 3"},
    ),
    159: (
        "Overriding draft model max model len from 8192 to 4096",
        {"spec.draft_max_len": "8192 -> 4096"},
    ),
    160: (
        "warning: argument 'max_num_seqs' currently has no effect in the async frontend, "
        "ignoring it",
        {"frontend.ignored_arg": "max_num_seqs"},
    ),
    164: (
        "CUDA error (illegal memory access): an illegal memory access was encountered",
        {"kernel.cuda_error": "an illegal memory access was encountered (illegal memory access)"},
    ),
    171: (
        "FlashInfer resolved query dtypes: fp16,bf16",
        {"kernel.flashinfer_dtypes": "fp16,bf16"},
    ),
    173: (
        "RuntimeError: Worker proc VllmWorker-3.2:3 died unexpectedly",
        {"startup": "failed (worker died)"},
    ),
    176: (
        "RuntimeError: Module vllm_flash_attn was found but failed to import",
        {"kernel.module_missing": "vllm_flash_attn"},
    ),
    177: (
        "ImportError: libcudart.so.12: cannot open shared object file: No such file or directory",
        {"kernel.missing_lib": "libcudart.so.12"},
    ),
    182: (
        "torch.OutOfMemoryError: memory allocation failed with OOM on device 0 while trying "
        "to allocate 2147483648 bytes (free: 1024, total: 81529)",
        {"torch.oom_device": 0, "torch.oom_requested_mib": 2048},
    ),
    195: (
        "Disable prefill CUDA graph because cudagraph_mode is FULL",
        {"cuda_graph.prefill": "disabled"},
    ),
    201: (
        "(Worker_TP7 pid=965) ERROR 12-02 13:01:00 [multiproc_executor.py:1063] WorkerProc "
        "hit an exception.",
        {"startup.error": "WorkerProc hit an exception (see worker stack)"},
    ),
}


def _parsed_keys(line: str) -> dict:
    return servediff.parse(line)["facts"]


def test_the_synthetic_lines_match_their_rules():
    for position, (line, expected) in SYNTHETIC.items():
        pattern, _emit = servediff.LINE_RULES[position]
        assert pattern.search(servediff._normalize(line)) is not None, f"rule {position} no longer matches its line"
        facts = _parsed_keys(line)
        for key, value in expected.items():
            assert key in facts, f"rule {position} matched but did not emit {key}"
            assert value in facts[key].values, f"rule {position}: {key} is {facts[key].values}, expected {value}"


def test_the_corpus_gap_equals_the_synthetic_gap():
    data = rule_coverage.coverage(ROOT)
    dead = set(data["dead"])
    assert set(SYNTHETIC) == dead, (
        "the rules with no corpus hits changed: "
        f"new without a line: {sorted(dead - set(SYNTHETIC))}, "
        f"now covered by the corpus: {sorted(set(SYNTHETIC) - dead)}"
    )


def test_the_coverage_tool_counts_every_rule_and_some_live_ones():
    data = rule_coverage.coverage(ROOT)
    assert data["rules"] == len(servediff.LINE_RULES)
    assert len(data["hits"]) == data["rules"]
    assert len(data["dead"]) < data["rules"], "no rule fired at all, which means the walk is broken"
    assert data["lines"] > 6_000
