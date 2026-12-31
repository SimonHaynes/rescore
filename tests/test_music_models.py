import numpy as np
import pytest

from rescore.transcriber import chords

torch = pytest.importorskip("torch")

from rescore.transcriber import nextnote  # noqa: E402
from benchmarks import train_music  # noqa: E402


def line(pitches, onsets=None, shift=0):
    n = len(pitches)
    onset = np.arange(n) * 24 if onsets is None else np.array(onsets)
    rng = np.random.default_rng(3)
    tones = np.roll(rng.integers(0, 2, (n, 12)).astype(np.float32), shift, 1)
    return nextnote.Line(
        onset, np.full(n, 24), np.array(pitches) + shift, onset % 96, np.full(n, 96),
        tones, 40,
    )  # fmt: skip


def test_labels_find_a_cadence_and_silence():
    beats = np.arange(0, 6 * 24 + 1, 24)
    triads = [(60, 64, 67), (65, 69, 72), (67, 71, 74, 77), (60, 64, 67)]
    notes = [(i * 24, i * 24 + 24, p, 1) for i, t in enumerate(triads) for p in t]
    path = chords.label(chords.beat_features(notes, beats), change=0.1)
    names = [(int(s % 12), chords.NAMES[s // 12]) for s in path[:4]]
    assert names == [(0, "maj"), (5, "maj"), (7, "7"), (0, "maj")]
    assert list(path[4:]) == [chords.N] * 2


def test_chord_posterior_is_a_distribution_that_transposes_with_the_music():
    torch.manual_seed(0)
    model = chords.build().eval()
    x = np.random.default_rng(0).random((9, 24)).astype(np.float32)
    up = np.concatenate([np.roll(x[:, :12], 5, 1), np.roll(x[:, 12:], 5, 1)], 1)
    a = chords.posterior(model, x, np.zeros(9))
    b = chords.posterior(model, up, np.zeros(9))
    assert np.allclose(a.sum(1), 1)
    rolled = np.roll(a[:, :84].reshape(9, 7, 12), 5, 2).reshape(9, 84)
    assert np.allclose(rolled, b[:, :84], atol=1e-5)


def test_predictions_only_use_the_past():
    torch.manual_seed(0)
    model = nextnote.build().eval()
    rng = np.random.default_rng(1)
    pitches = rng.integers(55, 80, 90)
    changed = pitches.copy()
    changed[70:] += 3
    a, b = (nextnote.score(model, line(p)) for p in (pitches, changed))
    # Note 70 itself changed, but its distribution depends on notes 0-69 only.
    assert np.allclose(a["leaps"][:71], b["leaps"][:71], atol=1e-5)
    assert not np.allclose(a["leaps"][71], b["leaps"][71], atol=1e-3)
    assert (a["leap"][1:] < 0).all() and np.allclose(np.exp(a["leaps"]).sum(1), 1)


def test_memory_learns_a_repeated_figure_but_never_from_itself():
    leaps = np.full((3, nextnote.INTERVALS), -np.log(nextnote.INTERVALS))
    states = np.eye(3, 8, dtype=np.float32)
    tune = line([60, 62, 69], [0, 24, 48])
    memory = nextnote.Memory(neighbours=2, apart=192)
    memory.add(states, tune, [1, 1, 1])
    memory.freeze()
    target = nextnote.interval_class(7)
    here = memory.blend(leaps, states, np.array([0, 24, 48]), "leap")
    later = memory.blend(leaps, states, np.array([960, 984, 1008]), "leap")
    assert np.allclose(here, leaps)
    assert later[2, target] > leaps[2, target] + 1


def test_harmony_for_a_line_comes_from_the_other_lines():
    bars = list(range(0, 96 * 8, 96))
    tune = [[i * 48, 48, 61 + i % 2] for i in range(16)]
    pad = [[b, 96, p] for b in bars for p in (48, 52, 55)]
    piece = {
        "bars": bars,
        "length": 96 * 8,
        "parts": [
            {"program": 40, "lines": [tune]},
            {"program": 48, "lines": [pad]},
        ],
    }
    first = next(train_music.lines(piece))
    assert set(np.flatnonzero(first.tones[3])) == {0, 4, 7}
