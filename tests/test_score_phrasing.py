import numpy as np

from rescore.transcriber import score_clock, score_phrasing


def _run_notes(gaps=None, *, start=4.0, pitches=None, count=9):
    """Small synthetic ascending figure, optionally with a changed contour."""
    if gaps is None:
        gaps = np.array([0.25, 0.29, 0.34, 0.40, 0.47, 0.55, 0.64, 0.75])
    times = start + np.r_[0.0, np.cumsum(gaps[: count - 1])]
    if pitches is None:
        pitches = 60 + 2 * np.arange(count)
    notes = [
        {"start": float(t), "end": float(t + 0.18), "pitch": int(p), "odds": 0.9}
        for t, p in zip(times, pitches)
    ]
    # This separate long note supplies the independent cadential release.
    notes.append({"start": 0.0, "end": float(times[-1] + 1.0), "pitch": 48, "odds": 0.9})
    return notes


def test_returning_tempo_marks_stable_contrast_and_return_but_ignores_constant_pace():
    # 16 bars each at 120, 80 and 120 BPM: the contrasting middle lasts long
    # enough to be a section, and the final section returns to the opening pace.
    beat_lengths = np.repeat(np.r_[np.full(16, 0.5), np.full(16, 0.75), np.full(16, 0.5)], 4)
    clock = {
        "tempo_marks": [[0, 120]],
        "bars": 48,
        "beats": 4,
        "beat_type": 4,
        "beat_durations": beat_lengths.tolist(),
        "bpm": 120,
        "tempo_unit": score_clock.tempo_unit(4, 4, 120),
    }

    score_phrasing.returning_tempo(clock)

    assert [bar for bar, _ in clock["tempo_marks"]] == [0, 16, 32]
    assert clock["tempo_marks"][0][1] == clock["tempo_marks"][-1][1]
    assert clock["tempo_marks"][1][1] < clock["tempo_marks"][0][1]
    assert clock["bpm"] == clock["tempo_marks"][0][1]

    constant = dict(clock, tempo_marks=[[0, 120]], beat_durations=np.full(48 * 4, 0.5).tolist())
    score_phrasing.returning_tempo(constant)
    assert constant["tempo_marks"] == [[0, 120]]


def test_closing_run_accepts_progressively_slowing_figure_that_resolves_on_downbeat():
    beats = np.arange(25, dtype=float) * 0.5
    notes = _run_notes()
    ticks = np.array([score_clock.beat_position(n["start"], beats) * score_clock.DIV for n in notes]).round().astype(int)

    result = score_phrasing.closing_run(notes, beats, ticks, bar_ticks=4 * score_clock.DIV)

    assert result is not None
    ids, first, step, last, tempo = result
    assert np.array_equal(ids, np.arange(9))
    assert first == 8 * score_clock.DIV
    assert step == score_clock.DIV // 2
    assert last % (4 * score_clock.DIV) == 0
    assert tempo == 0.5


def test_closing_run_rejects_repeated_erratic_constant_offbeat_and_short_figures():
    beats = np.arange(25, dtype=float) * 0.5

    def rejected(notes):
        ticks = np.array(
            [score_clock.beat_position(n["start"], beats) * score_clock.DIV for n in notes]
        ).round().astype(int)
        assert score_phrasing.closing_run(notes, beats, ticks, bar_ticks=4 * score_clock.DIV) is None

    repeated = _run_notes(pitches=[60, 62, 64, 66, 68, 70, 70, 74, 76])
    erratic = _run_notes(gaps=[0.25, 0.29, 0.34, 0.4, 0.47, 0.55, 0.64, 0.2])
    constant = _run_notes(gaps=np.full(8, 0.5))
    offbeat = _run_notes(start=4.25)
    too_short = _run_notes(count=7)
    for notes in (repeated, erratic, constant, offbeat, too_short):
        rejected(notes)


def test_close_preserves_held_lower_note_extends_final_release_and_builds_valid_playback():
    beats = np.arange(25, dtype=float) * 0.5
    notes = _run_notes()
    # The lower note in the fixture spans the figure and supplies its release.
    notes[-1]["quiet"] = notes[-1]["end"]
    ticks = np.array(
        [score_clock.beat_position(n["start"], beats) * score_clock.DIV for n in notes]
    ).round().astype(int)
    clock = {
        "beats": 4,
        "beat_type": 4,
        "bars": 12,
        "tempo_marks": [[0, 120]],
    }

    revised, fixed, run = score_phrasing.close(notes, beats, ticks, clock)

    assert run is not None
    assert run[0][-1] == 8
    assert np.all(np.diff(revised) > 0)
    assert len(clock["beat_durations"]) == clock["bars"] * clock["beats"]
    assert np.isfinite(clock["beat_durations"]).all()
    assert np.all(np.asarray(clock["beat_durations"]) > 0)
    assert fixed[8] == fixed[run[0][0]] + 8 * run[1]

    total = clock["bars"] * 4 * score_clock.DIV
    durations = np.full(len(notes), 12, dtype=int)
    final = score_phrasing.final_values(notes, fixed, durations, total, run)
    assert final[9] == total - fixed[9]
    assert final[8] == total - fixed[8]
    assert np.all(final[run[0][:-1]] == run[1])
    assert final[run[0][-1]] == total - fixed[run[0][-1]]

