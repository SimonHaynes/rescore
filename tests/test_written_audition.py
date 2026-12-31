"""An engraved score remains listenable with only sparse metronome changes."""
import numpy as np
import pytest

from rescore.transcriber import partaudio


def example():
    return {
        "bars": 3, "beats": 4, "beat_type": 4, "divisions": 48,
        "pickup_ticks": 24, "bpm": 120, "tempo_marks": [[0, 120], [2, 60]],
        "parts": [{"program": 73, "lines": [[[168, 24, 65], [192, 48, 64], [384, 48, 62]]]}],
    }


def test_no_tracking_clock_means_use_printed_tempo_changes_and_trim_leading_silence():
    score = example()
    assert np.allclose(partaudio.tracks(score)[0][1], [(0., .25, 65), (.25, .75, 64), (2.25, 3.25, 62)])
    assert partaudio.bar_interval(score, [0, 0]) == pytest.approx((0., .25))
    assert partaudio.bar_interval(score, [1, 2]) == pytest.approx((.25, 6.25))
    with pytest.raises(ValueError):
        partaudio.bar_interval(score, [0, 3])


def test_performance_timing_wins_in_audition_and_respects_printed_bar_numbers():
    score = example()
    score.update(origin=-1.0, beat_durations=[.4] * 12)
    assert partaudio.bar_interval(score, [0, 0]) == pytest.approx((.4, .6))
    assert partaudio.bar_interval(score, [1, 1]) == pytest.approx((.6, 2.2))
    assert partaudio.tracks(score)[0][1][-1] == pytest.approx((2.2, 2.6, 62))


def test_compound_meter_and_dynamic_offsets():
    score = example()
    score.pop("pickup_ticks")
    score.update(beats=6, beat_type=8)
    assert partaudio.bar_interval(score, [1, 2]) == pytest.approx((0., 3.))
    assert partaudio.bar_interval(score, [3, 3]) == pytest.approx((3., 6.))
    part = score["parts"][0]
    part.update(dynamics=[[1, "p"], [2, "f", 24]], hairpins=[[1, 2, "crescendo", 24, 24]],
                accents=[2], lines=[[[0, 24, 65], [96, 48, 64], [144, 24, 64], [168, 24, 62]]])
    levels = partaudio.velocities(score, part)
    assert levels[0] == 55 and levels[1] == 74
    assert levels[2] > levels[3] == 94


def test_no_expression_keeps_the_existing_level():
    score = example()
    assert partaudio.velocities(score, score["parts"][0]) == [84] * 3
