import numpy as np

from rescore.transcriber import lines


def duet():
    high = [(t * 0.5, t * 0.5 + 0.48, 72 + [0, 2, 4, 5][t % 4]) for t in range(32)]
    low = [(t * 1.0, t * 1.0 + 0.95, 48 + [0, 5, 7][t % 3]) for t in range(16)]
    return high, low


def test_two_players_are_counted_and_separated():
    high, low = duet()
    notes = sorted(high + low)
    assert lines.how_many(notes) == 2
    owner = lines.split(notes, 2)
    for part in (high, low):
        assert len({owner[notes.index(n)] for n in part}) == 1


def test_a_held_note_keeps_its_line_when_another_enters_nearby():
    notes = [(0.0, 4.0, 60), (0.0, 0.9, 64), (1.0, 1.9, 62), (2.0, 2.9, 61)]
    owner = lines.split(notes, 2, start=[64, 60])
    assert len(set(owner[1:])) == 1 and owner[0] != owner[1]


def test_extra_chord_notes_join_a_line_and_empty_input_is_fine():
    owner = lines.split([(0.0, 1.0, p) for p in (60, 64, 67)], 2)
    assert set(owner) == {0, 1}
    assert len(lines.split([], 3)) == 0
    assert np.array_equal(lines.polyphony([]), [0])
