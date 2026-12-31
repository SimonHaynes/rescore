from benchmarks.attack_groups import breakdown


def test_register_recall_and_exact_unison_deduplication():
    notes = [(0, 1, 40), (0, 0.8, 40), (1, 2, 60), (2, 3, 80)]
    result = breakdown(notes, [(0.02, 40), (1.04, 60), (2.04, 80)])
    assert result == {
        "bass_recall": 1.0,
        "middle_recall": 1.0,
        "high_recall": 1.0,
        "repeat_recall": 0.0,
        "fresh_recall": 1.0,
    }


def test_overlapping_and_close_same_pitch_are_repeats():
    notes = [(0, 0.5, 55), (0.6, 0.7, 55), (0.75, 0.8, 55)]
    result = breakdown(notes, [(0, 55), (0.6, 55), (0.75, 55)])
    assert result["repeat_recall"] == 1.0
    assert result["fresh_recall"] == 1.0


def test_empty_categories_and_unison_matching():
    result = breakdown([(0, 0.1, 48), (0, 0.2, 48)], [(0, 48)])
    assert result["middle_recall"] == 1.0
    assert result["bass_recall"] == result["high_recall"] == 0.0
    assert result["repeat_recall"] == 0.0
    assert result["fresh_recall"] == 1.0


def test_moving_a_candidate_cannot_match_two_notes():
    from benchmarks.boundaries import matched_attacks, timed_counts

    refs = [(1.0, 40), (1.15, 40), (1.0, 47)]
    proposed = [(1.08, 40)]
    assert timed_counts(refs, proposed) == (0, 3, 1)
    assert matched_attacks(refs, proposed, 0.12) == {(1.0, 40)}
    assert timed_counts(refs, [(1.05, 40)] * 2) == (1, 3, 1)
