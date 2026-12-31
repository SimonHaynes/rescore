import numpy as np

from rescore.transcriber import score_bars, score_clock


def test_regular_meters_and_nonzero_phase_are_exactly_stable():
    beats = np.arange(181, dtype=float) * 0.5

    for size, phase in ((4.0, 0.0), (3.0, 0.0), (1.5, 0.0), (4.0, 1.0)):
        downbeats = (phase + np.arange(40) * size) * 0.5
        revised, revised_phase, corrections = score_bars.revise(
            beats, downbeats, size, phase
        )

        assert np.array_equal(revised, beats)
        assert revised_phase == phase
        assert corrections == 0


def test_short_sections_and_missing_downbeat_cues_do_not_change_clock():
    beats = np.arange(80, dtype=float) * 0.5
    downbeats = np.arange(20, dtype=float) * 2.0

    for cues in (downbeats[:5], downbeats[::2]):
        revised, phase, corrections = score_bars.revise(beats, cues, 4.0, 0.0)
        assert np.array_equal(revised, beats)
        assert phase == 0.0
        assert corrections == 0

    short = beats[:31]
    revised, phase, corrections = score_bars.revise(short, downbeats, 4.0, 0.0)
    assert np.array_equal(revised, short)
    assert phase == 0.0
    assert corrections == 0


def test_persistent_half_beat_phase_shift_gets_one_stable_correction():
    beats = np.arange(181, dtype=float) * 0.5
    for shift in (0.5, 1.0):
        bar_positions = np.arange(41, dtype=float) * 4.0
        bar_positions[21:] += shift
        downbeats = bar_positions * 0.5

        revised, phase, corrections = score_bars.revise(beats, downbeats, 4.0, 0.0)

        assert corrections == 1
        assert phase == 0.0
        assert np.all(np.diff(revised) > 0)
        revised_positions = score_clock.beat_position(downbeats, revised)
        intervals = np.diff(revised_positions)
        original_positions = score_clock.beat_position(downbeats, beats)
        assert original_positions[21] - original_positions[20] == 4.0 + shift
        # The corrected clock restores regular spacing and does not oscillate.
        assert np.allclose(intervals, 4.0)


def test_isolated_spurious_downbeat_cue_is_ignored():
    beats = np.arange(161, dtype=float) * 0.5
    downbeats = np.arange(40, dtype=float) * 2.0
    downbeats = np.sort(np.r_[downbeats, 17.5 * 0.5])

    revised, phase, corrections = score_bars.revise(beats, downbeats, 4.0, 0.0)

    assert np.array_equal(revised, beats)
    assert phase == 0.0
    assert corrections == 0


def test_fixed_layout_ignores_barline_correction_penalty():
    beats = np.arange(81, dtype=float) * 0.5
    notes = [
        {"start": 0.0, "end": 0.25, "pitch": 60, "odds": 1.0},
        {"start": 19.5, "end": 19.75, "pitch": 62, "odds": 1.0},
    ]
    grid = {"beats": beats, "meter": 4, "raw_downbeats": np.arange(20) * 0.5}

    ordinary_edges, ordinary = score_clock.layout(notes, grid, fixed=True, meter=(4, 4))
    guarded_edges, guarded = score_clock.layout(
        notes, grid, fixed=True, meter=(4, 4), bar_penalty=0.0
    )

    assert np.array_equal(guarded_edges, ordinary_edges)
    assert guarded == ordinary
