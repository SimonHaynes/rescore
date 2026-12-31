import json
import subprocess

import pytest

from rescore.transcriber import labelled

CHECK = """
import importlib.util, json, sys
spec = importlib.util.spec_from_file_location("worker", sys.argv[1])
worker = importlib.util.module_from_spec(spec)
spec.loader.exec_module(worker)
from muscriptor.events import ChunkBoundary
from muscriptor.tokenizer.mt3 import MT3Tokenizer

vocab = MT3Tokenizer(instrument_vocabulary="MT3_FULL_PLUS", max_shift_steps=1001)._vocab
ids = {(e.type, e.value): i for i, e in enumerate(vocab)}
log = []

def stream():
    def say(kind, value, p=None):
        # Forced tokens (p is None) leave no trace in the log.
        i = ids[kind, value]
        if p is not None:
            log.append((p, [[i, p]]))
        return i
    yield ChunkBoundary(0.0, 5.0)
    yield say("tie", 0, 0.99)
    yield say("shift", 100, 0.8)
    yield say("program", 40, 0.7)
    yield say("velocity", 1, 0.99)
    yield say("pitch", 69, 0.9)
    yield say("pitch", 72, 0.6)
    yield say("shift", 200, 0.5)
    yield say("velocity", 0, 0.99)
    yield say("pitch", 72, 0.95)
    log.append((1.0, []))  # the end-of-chunk token is dropped upstream
    yield ChunkBoundary(5.0, None)
    yield say("program", 40)
    yield say("pitch", 69)
    yield say("tie", 0)
    yield say("shift", 50, 0.4)
    yield say("velocity", 0, 0.99)
    yield say("pitch", 69, 0.9)

print(json.dumps(worker.collect(stream(), log, vocab, str)))
"""


@pytest.mark.skipif(not labelled.ready(), reason="MuScriptor is not installed")
def test_worker_keeps_probabilities_aligned_with_notes():
    result = subprocess.run(
        [str(labelled.PYTHON), "-I", "-c", CHECK, str(labelled.WORKER)],
        capture_output=True,
        text=True,
        check=True,
    )
    held, short = json.loads(result.stdout)
    assert (held["pitch"], held["start"], held["end"]) == (69, 1.0, 5.5)
    assert (short["pitch"], short["start"], short["end"]) == (72, 1.0, 2.0)
    assert (held["p_time"], held["p_instrument"], held["p_pitch"]) == (0.8, 0.7, 0.9)
    assert short["p_pitch"] == 0.6


def test_present_ignores_flickering_instruments():
    def note(name, start, sure=0.9):
        return {
            "start": start,
            "end": start + 1,
            "instrument": name,
            "p_pitch": sure,
            "p_time": 1,
            "p_instrument": sure,
        }

    notes = [note("violin", t) for t in range(60)] + [note("cello", t) for t in range(30)]
    notes += [note("tuba", 7), note("drums", 1)]
    assert labelled.present(notes) == ["cello", "violin"]
