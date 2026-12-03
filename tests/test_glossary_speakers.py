"""The three `ple.*` glosses describe three lines printed by two different processes.

vllm#54559 prints `Registrations complete` and `Busy-loop started.` from
`PleOffloadWorker pid=616`, and `Worker ready - 1 PleOffloadLayer(s)` from
`Worker_TP0_EP0 pid=356` — the engine-side TP worker that received the registration.

The first version of the `ple.ready` gloss called it "the worker's own claim that it is up",
which makes a reader quote pid 356 as the offload worker. `explain` prints that text, so this
is a wrong statement about a real line, not a wording preference: assert the speaker against
the corpus instead of trusting the prose.
"""

import re
from pathlib import Path

from servediff import glossary

ROOT = Path(__file__).resolve().parent.parent
FIXTURE = ROOT / "tests" / "fixtures" / "vllm-issue-2026-12" / "54559-stall-after-oom-burst.log"

PREFIX = re.compile(r"\((PleOffloadWorker|Worker_TP\d+_EP\d+) pid=(\d+)\)")


def _speaker(needle: str) -> str:
    for line in FIXTURE.read_text(encoding="utf-8").splitlines():
        if needle in line:
            m = PREFIX.search(line)
            assert m, f"{needle}: no prefixed pid on that line"
            return m.group(1)
    raise AssertionError(f"{needle}: not in {FIXTURE.name}")


def test_the_ready_gloss_names_the_tp_worker_that_prints_it():
    speaker = _speaker("Worker ready -")
    assert speaker.startswith("Worker_TP"), "the fixture changed shape; re-read the gloss"
    g = glossary.GLOSSARY["ple.ready"]
    text = f"{g.what} {g.trap}"
    assert speaker in text, f"ple.ready does not name {speaker}, the process that prints it"
    assert "own claim" not in text, "ple.ready is back to calling the TP worker 'the worker'"


def test_the_registration_and_busy_loop_glosses_name_the_offload_worker():
    assert _speaker("Registrations complete") == "PleOffloadWorker"
    assert _speaker("Busy-loop started.") == "PleOffloadWorker"
    assert "PLE-offload worker" in glossary.GLOSSARY["ple.registration"].what
    assert "PLE-offload worker" in glossary.GLOSSARY["ple.busy_loop"].what
