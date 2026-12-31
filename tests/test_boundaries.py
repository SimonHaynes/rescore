import csv

import numpy as np

from benchmarks.boundaries import attack_counts, reference


def test_reference_merges_unisons_keeps_repeats_and_filters(tmp_path):
    directory = tmp_path / "03_NoteAnnotations/Note-Level-Alignment"
    directory.mkdir(parents=True)
    rows = [
        ("Flute", 60, 0.0),
        ("Violin", 60, 0.0),
        ("Flute", 60, 0.2),
        ("Timpani", 61, 0.1),
        ("Flute", 23, 0.1),
        ("Flute", 100, 0.1),
        ("Flute", 62, -0.1),
        ("Flute", 63, 1.0),
        ("Flute", 64, 0.04),
    ]
    with (directory / "sample.csv").open("w", newline="") as stream:
        writer = csv.writer(stream, delimiter=";")
        writer.writerow(["instrument", "pitch", "start_sec", "end_sec"])
        writer.writerows([(*r, r[2] + (0.001 if r[1] == 64 else 0.2)) for r in rows])
    roll = reference(tmp_path, "sample.wav", 5, 0.1)
    assert roll.sum() == 2
    assert roll.dtype == np.bool_
    assert roll.shape == (5, 76)
    assert np.flatnonzero(roll[:, 60 - 24]).tolist() == [0, 2]
    assert np.flatnonzero(roll.any(axis=1)).tolist() == [0, 2]


def test_attack_counts_respects_50ms_tolerance():
    truth = np.zeros((10, 76), dtype=bool)
    pred = np.zeros_like(truth)
    truth[2, 40] = truth[3, 40] = True
    pred[1, 40] = pred[9, 40] = True
    assert attack_counts(truth, pred, 0.01) == (1, 2, 2)


def test_attack_counts_is_one_to_one():
    truth = np.zeros((8, 76), dtype=bool)
    pred = np.zeros_like(truth)
    truth[3, 50] = True
    pred[2, 50] = pred[3, 50] = pred[4, 50] = True
    assert attack_counts(truth, pred, 0.01) == (1, 1, 3)


def test_continuous_onset_matching_deduplicates_unisons():
    from benchmarks.boundaries import timed_counts

    truth = [(0.20, 60), (0.20, 60), (0.28, 60), (0.60, 67)]
    estimates = [(0.25, 60), (0.26, 60), (0.651, 67), (0.6, 68)]
    assert timed_counts(truth, estimates) == (2, 3, 4)


def test_attacks_split_a_held_voice_on_the_beat_without_a_rest():
    from rescore.transcriber.recover import attack_grid
    from rescore.transcriber.structure import _support

    times = np.arange(17) / 8
    learned = attack_grid([[0.0, 1.0, 48, 0.95], [0.973, 2.0, 48, 0.94]], times)
    assert np.flatnonzero(learned[:, 48]).tolist() == [0, 8]
    strength = np.zeros_like(learned)
    strength[:, 48] = 0.98
    assert _support(strength, learned, 16, None, [], bass=True, learned=learned) == [
        [0, 8, 48],
        [8, 8, 48],
    ]
    assert _support(
        strength, learned, 16, None, [], bass=True, learned=learned * 0
    ) == [[0, 16, 48]]
