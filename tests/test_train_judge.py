import pytest

pytest.importorskip("sklearn")

from benchmarks.train_judge import claim


def test_the_strong_note_wins_over_a_weak_double():
    notes = [
        {"start": 0.97, "pitch": 60, "heard": 0.1, "named": 0},
        {"start": 1.01, "pitch": 60, "heard": 0.9, "named": 0},
        {"start": 1.01, "pitch": 61, "heard": 0.9, "named": 0},
    ]
    assert claim(notes, [[1.0, 2.0, 60, 1]]).tolist() == [False, True, False]
