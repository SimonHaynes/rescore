from itertools import pairwise

import numpy as np
import pytest

from rescore.transcriber import partaudio, score_clock, score_parts, written


def score_note(start, end, pitch, **extra):
    return {"start": start, "end": end, "pitch": pitch, "odds": 0.9, **extra}


def test_register_and_timbre_features_are_finite_for_full_register_and_chords():
    pitches = list(range(24, 100))
    notes = [score_note(0.0, 0.2, pitch, frame=5) for pitch in pitches]
    notes += [score_note(0.5, 0.8, 60, frame=20), score_note(0.5, 0.7, 67, frame=20)]
    register = score_parts.register(notes)
    assert register.shape == (len(notes), 19)
    assert np.isfinite(register).all()
    chord_rows = register[-2:]
    assert np.all(chord_rows[:, 1] >= 0)
    assert np.all(chord_rows[:, 2] >= 0)

    rng = np.random.default_rng(17)
    maps = rng.normal(size=(64, 76, 3)).astype(np.float32)
    neural = rng.normal(0.0, 0.05, size=(64, 76, 20)).astype(np.float32)
    timbre = score_parts.timbre(notes, maps, neural)
    assert timbre.shape == (len(notes), 64)
    assert timbre.dtype == np.float32
    assert np.isfinite(timbre).all()


def test_successors_are_one_to_one_time_increasing_and_cycle_free_on_scrambled_input():
    seconds = np.array([1.0, 0.0, 1.5, 0.5, 2.0])
    ends = seconds + 0.2
    pitches = np.array([64, 60, 65, 62, 67])
    probability = np.full((len(seconds), len(score_parts.NAMES)), 0.1)
    successor = score_parts.successors(seconds, ends, pitches, probability)

    assert successor.shape == seconds.shape
    assert np.all((successor == -1) | ((successor >= 0) & (successor < len(seconds))))
    targets = successor[successor >= 0]
    assert len(targets) == len(set(targets.tolist()))
    for source, target in enumerate(successor):
        if target >= 0:
            assert seconds[target] > seconds[source]
    # Strictly increasing times on every edge imply the graph cannot cycle.
    assert score_parts.successors([], [], []).size == 0


def test_smoothing_is_normalized_and_uses_clear_future_evidence():
    notes = [score_note(0.0, 0.2, 60), score_note(0.5, 0.7, 61)]
    flute = score_parts.NAMES.index("flute")
    oboe = score_parts.NAMES.index("oboe")
    evidence = np.full((2, len(score_parts.NAMES)), 1e-4)
    evidence[0, [flute, oboe]] = 0.5
    evidence[1, flute] = 0.99
    evidence[1, oboe] = 0.01
    before = score_parts.smooth(notes, evidence, strength=0)
    after = score_parts.smooth(notes, evidence, strength=1)

    assert before.shape == after.shape == evidence.shape
    assert np.isfinite(after).all()
    assert np.allclose(after.sum(axis=1), 1.0)
    assert before[0, flute] == pytest.approx(before[0, oboe])
    assert after[0, flute] > after[0, oboe]


def test_constraints_keep_soft_register_evidence_and_zero_disallowed_names():
    pitches = np.array([24, 60, 99])
    likelihood = np.ones((len(pitches), len(score_parts.NAMES)))
    prob = score_parts.constrain(pitches, likelihood, allowed=["flute", "contrabass"])
    flute = score_parts.NAMES.index("flute")
    bass = score_parts.NAMES.index("contrabass")
    violin = score_parts.NAMES.index("violin")

    assert prob.shape == likelihood.shape
    assert np.isfinite(prob).all()
    assert np.all(prob[:, [i for i in range(len(score_parts.NAMES)) if i not in (flute, bass)]] == 0)
    assert 0 < prob[0, flute] < prob[0, bass]
    assert prob[2, flute] > prob[0, flute]
    assert prob[1, violin] == 0
    with pytest.raises(ValueError, match="No supported"):
        score_parts.constrain(pitches, likelihood, allowed=[])


def test_make_parts_orders_parts_sorts_chords_and_keeps_sustain_separate():
    notes = [
        score_note(2.0, 2.5, 72, instrument="violin", tick=96, length=24),
        score_note(0.5, 1.0, 67, instrument="violin", tick=24, length=24),
        score_note(0.0, 1.0, 60, instrument="violin", tick=0, length=48),
        score_note(0.0, 1.0, 60, instrument="violin", tick=0, length=48, odds=0.4),
        score_note(0.0, 1.0, 64, instrument="violin", tick=0, length=48),
        score_note(0.0, 0.5, 79, instrument="flute", tick=0, length=24),
    ]
    parts, events = written.make_parts(notes, wanted=None)

    assert [part["name"] for part in parts] == ["Flute", "Violin", "Violin"]
    assert [part["id"] for part in parts] == ["p1", "p2", "p3"]
    violin_parts = [part for part in parts if part["name"] == "Violin"]
    rendered = [entry for part in violin_parts for line in part["lines"] for entry in line]
    assert len(rendered) == 4  # duplicate same-pitch onset is collapsed
    assert sorted((tick, pitch) for tick, duration, pitch in rendered) == [
        (0, 60), (0, 64), (24, 67), (96, 72)
    ]
    for part in violin_parts:
        for line in part["lines"]:
            by_tick = {}
            for tick, duration, pitch in line:
                assert duration > 0
                assert 24 <= pitch <= 99
                by_tick.setdefault(tick, []).append((duration, pitch))
            ordered_ticks = sorted(by_tick)
            for tick in ordered_ticks:
                assert [pitch for _, pitch in by_tick[tick]] == sorted(
                    pitch for _, pitch in by_tick[tick]
                )
            for first, second in pairwise(ordered_ticks):
                first_end = first + max(duration for duration, _ in by_tick[first])
                assert first_end <= second
    assert any(tick == 0 and duration == 48 and pitch == 60 for tick, duration, pitch in rendered)
    assert {event["part"] for event in events} == {"p1", "p2", "p3"}


def test_orchestral_name_aliases_and_unknown_names():
    assert written.resolve_names(["French horn", "violoncello", "Flutes", "double bass"]) == [
        "horn", "cello", "flute", "contrabass"
    ]
    assert written.resolve_names(None) is None
    with pytest.raises(ValueError, match="Unknown written-score instrument"):
        written.resolve_names(["Bass Clarinet"])


def test_tempo_marks_ignore_isolated_rubato_and_mark_sustained_change():
    lengths = np.full(50, 2.0)
    lengths[10] = 3.2  # isolated slow bar
    lengths[25:] = 2.5  # sustained slower section
    bar_seconds = np.r_[0.0, np.cumsum(lengths)]

    marks = score_clock.tempo_marks(bar_seconds, quarters=4)
    assert marks[0] == [0, 120]
    assert marks[1] == [25, 96]
    assert len(marks) == 2


def test_partaudio_tracks_uses_48_divisions_for_eighth_note_beats_in_3_8():
    score = {
        "origin": 5.0,
        "beat_type": 8,
        "divisions": 48,
        "beat_durations": [0.3, 0.32, 0.28],
        "parts": [{
            "program": 73,
            "lines": [[[0, 12, 60], [24, 24, 62], [48, 12, 64]]],
        }],
    }
    tracks = partaudio.tracks(score)
    assert len(tracks) == 1
    program, notes = tracks[0]
    assert program == 73
    assert np.allclose(notes, [(5.0, 5.15, 60), (5.3, 5.62, 62), (5.62, 5.76, 64)])
