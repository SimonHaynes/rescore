import numpy as np
import pytest

from rescore.transcriber import score_duration, score_values


def note(start, pitch, *, end=None, odds=0.9):
    end = start + 0.25 if end is None else end
    return {
        "pitch": pitch,
        "start": float(start),
        "end": float(end),
        "odds": float(odds),
        "release": float(end),
        "quiet": float(end),
        "silent": float(end),
    }


def inputs():
    notes = [note(0.25, 60), note(1.0, 64), note(2.0, 72)]
    beats = np.arange(0.0, 9.0, dtype=np.float64)
    ticks = np.array([12, 48, 96], dtype=np.int64)
    maps = np.zeros((180, 76, 6), dtype=np.float32)
    return notes, beats, ticks, maps


def test_blend_is_in_probability_space_and_keeps_note_order():
    notes, beats, ticks, maps = inputs()
    # The 54th feature is attack confidence, the first new column.
    wide = {
        "intercept": 0,
        "trees": np.array([[[53, .5, 1, 2, 0], [-1, 0, 0, 0, -np.log(3)],
                            [-1, 0, 0, 0, np.log(3)]]]),
    }
    base = {"intercept": 0, "trees": []}
    notes[1]["odds"] = .25
    predicted = score_duration.probabilities(notes, beats, ticks, maps, base, wide, .75)
    assert predicted.shape == (len(notes), len(score_values.VALUES))
    np.testing.assert_allclose(predicted[[0, 2]], .6875)
    np.testing.assert_allclose(predicted[1], .3125)


def test_phrase_model_requires_valid_maps_and_parameters():
    notes, beats, ticks, maps = inputs()
    params = {"intercept": 0, "trees": []}
    for invalid in (None, maps[:0], maps[:, :, :3]):
        with pytest.raises(ValueError, match="maps"):
            score_duration.probabilities(notes, beats, ticks, invalid, params, params, .75)
    for weight in (-.2, 1.1, np.nan):
        with pytest.raises(ValueError, match="weight"):
            score_duration.probabilities(notes, beats, ticks, maps, params, params, weight)
    with pytest.raises(ValueError, match="model"):
        score_duration.probabilities(notes, beats, ticks, maps, params, None, .75)


def test_phrase_values_is_finite_order_independent_and_preserves_base_columns():
    notes, beats, ticks, maps = inputs()
    evidence = score_duration.PhraseValues(notes, beats, ticks, maps)
    all_rows = evidence.features(np.array([0, 1, 2]))
    subset = evidence.features(np.array([2, 0]))
    width = len(score_values.VALUES)

    assert all_rows.shape == (3 * width, 106)
    assert subset.shape == (2 * width, 106)
    assert all_rows.dtype == np.float32
    assert np.isfinite(all_rows).all()
    all_by_note = all_rows.reshape(3, width, 106)
    subset_by_note = subset.reshape(2, width, 106)
    np.testing.assert_array_equal(subset_by_note, all_by_note[[2, 0]])

    base = score_values.ValueEvidence(notes, beats, ticks).features(np.array([0, 1, 2]))
    np.testing.assert_array_equal(all_rows[:, :53], base)


def test_later_note_changes_context_for_first_note():
    notes, beats, ticks, maps = inputs()
    first_only = score_duration.PhraseValues(notes[:1], beats, ticks[:1], maps)
    with_later = score_duration.PhraseValues(notes, beats, ticks, maps)
    before = first_only.features(np.array([0]))
    after = with_later.features(np.array([0]))

    assert np.any(before[:, 53:] != after[:, 53:])


def test_context_uses_frame_evidence_from_either_voice_by_maximum():
    notes, beats, ticks, maps = inputs()
    pitch_index = 60 - 24
    frame_index = 100
    first_voice = maps.copy()
    second_voice = maps.copy()
    first_voice[frame_index, pitch_index, 1] = 0.8
    second_voice[frame_index, pitch_index, 4] = 0.8
    empty = score_duration.PhraseValues(notes, beats, ticks, maps).features(
        np.array([0])
    )
    from_first = score_duration.PhraseValues(notes, beats, ticks, first_voice).features(
        np.array([0])
    )
    from_second = score_duration.PhraseValues(
        notes, beats, ticks, second_voice
    ).features(np.array([0]))

    np.testing.assert_array_equal(from_first[:, :53], empty[:, :53])
    np.testing.assert_array_equal(from_second[:, :53], empty[:, :53])
    np.testing.assert_array_equal(from_first[:, 53:], from_second[:, 53:])
    assert np.any(from_first[:, 53:] != empty[:, 53:])


def test_single_note_near_end_of_short_map_is_clipped_safely():
    notes = [note(0.04, 75, end=0.08)]
    beats = np.array([0.0, 0.3, 0.6], dtype=np.float64)
    ticks = np.array([0], dtype=np.int64)
    maps = np.zeros((5, 76, 6), dtype=np.float32)
    maps[-1, 75 - 24, 1] = 0.7
    rows = score_duration.PhraseValues(notes, beats, ticks, maps).features(
        np.array([0])
    )

    assert rows.shape == (len(score_values.VALUES), 106)
    assert rows.dtype == np.float32
    assert np.isfinite(rows).all()
