from collections import Counter

import numpy as np

from benchmarks.written_symbolic import TICKS_PER_QUARTER, symbolic


def event(quarter, pitch=60, duration=1.0, instrument="violin", **extra):
    return {"quarter": quarter, "pitch": pitch, "duration": duration,
            "instrument": instrument, **extra}


def _brute_offset(reference, estimates):
    ref = [(x["pitch"], round(x["quarter"] * 48)) for x in reference]
    est = [(x["pitch"], round(x["quarter"] * 48)) for x in estimates]
    if not ref or not est:
        return 0
    candidates = {0}
    candidates.update(a_tick - b_tick for a_pitch, a_tick in ref
                      for b_pitch, b_tick in est if a_pitch == b_pitch)
    ref_counts = Counter(ref)
    def hits(shift):
        shifted = Counter((pitch, tick + shift) for pitch, tick in est)
        return sum((ref_counts & shifted).values())
    best = max(hits(shift) for shift in candidates)
    return min((shift for shift in candidates if hits(shift) == best),
               key=lambda shift: (abs(shift), shift))


def test_playback_seconds_are_ignored_and_exact_written_events_score_100():
    reference = [event(0, 60, 1, start=100), event(1, 64, 0.5, start=0)]
    estimates = [event(0, 60, 1, start=800), event(1, 64, 0.5, start=3)]
    result = symbolic(reference, estimates)
    assert result == {
        "offset_ticks": 0,
        "position_f1": 100.0,
        "written_f1": 100.0,
        "labelled_written_f1": 100.0,
    }


def test_one_global_integer_translation_is_selected_and_applied():
    reference = [event(q, 60 + 2 * i) for i, q in enumerate([0, 1, 2, 4])]
    estimates = [event(q + 1.25, 60 + 2 * i) for i, q in enumerate([0, 1, 2, 4])]
    result = symbolic(reference, estimates)
    assert result["offset_ticks"] == -60
    assert result["position_f1"] == 100
    assert result["written_f1"] == 100


def test_translation_ties_choose_smallest_absolute_then_signed_offset():
    reference = [event(10 / 48, 60)]
    estimates = [event(8 / 48, 60), event(12 / 48, 60)]
    result = symbolic(reference, estimates)
    assert result["offset_ticks"] == -2
    assert result["position_f1"] == 200 / 3


def test_doublings_missing_extra_duration_pitch_and_label_errors_use_all_events():
    reference = [
        event(0, 60, 1, "Violin 1"),
        event(0, 60, 1, "Violin 2"),
        event(1, 62, 0.5, "Flute"),
    ]
    estimates = [
        event(0, 60, 1, "Violin"),
        event(0, 60, 1, "Viola"),
        event(1, 62, 0.625, "Flute"),  # duration mismatch
        event(2, 63, 0.5, "Oboe"),  # extra and wrong pitch
    ]
    result = symbolic(reference, estimates)
    assert result["offset_ticks"] == 0
    assert result["position_f1"] == 200 * 3 / 7
    assert result["written_f1"] == 200 * 2 / 7
    assert result["labelled_written_f1"] == 200 / 7


def test_no_rescaling_is_allowed_for_gradually_drifting_positions():
    reference = [event(q, pitch) for q, pitch in [(0, 60), (1, 62), (2, 64)]]
    estimates = [event(q, pitch) for q, pitch in [(0, 60), (1.1, 62), (2.2, 64)]]
    result = symbolic(reference, estimates)
    assert result["position_f1"] == 200 / 6
    assert result["offset_ticks"] == 0  # tie-break favors the zero translation


def test_empty_tiny_and_subtick_rounding_inputs_are_safe():
    empty = symbolic([], [])
    assert empty == {
        "offset_ticks": 0,
        "position_f1": 0.0,
        "written_f1": 0.0,
        "labelled_written_f1": 0.0,
    }
    assert symbolic([event(0)], [event(0)]) == {
        "offset_ticks": 0,
        "position_f1": 100.0,
        "written_f1": 100.0,
        "labelled_written_f1": 100.0,
    }
    assert symbolic([event(0.5 / 48)], [event(0)]) ["position_f1"] == 100


def test_fft_translation_matches_randomized_small_brute_force():
    rng = np.random.default_rng(211)
    for _ in range(25):
        reference = [
            event(int(rng.integers(-4, 12)) / 48, int(rng.integers(58, 63)),
                  int(rng.integers(3, 25)) / 48)
            for _ in range(int(rng.integers(1, 15)))
        ]
        estimates = [
            event(int(rng.integers(-5, 13)) / 48, int(rng.integers(58, 63)),
                  int(rng.integers(3, 25)) / 48)
            for _ in range(int(rng.integers(0, 15)))
        ]
        assert symbolic(reference, estimates)["offset_ticks"] == _brute_offset(
            reference, estimates
        )


def test_tick_resolution_is_48_per_quarter():
    result = symbolic([event(1 / 48)], [event(0)])
    assert TICKS_PER_QUARTER == 48
    assert result["offset_ticks"] == 1
