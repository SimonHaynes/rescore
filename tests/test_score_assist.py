import numpy as np

from benchmarks.score_assist import attack_metrics, dtw_map


def test_dtw_maps_and_rejects_local_mismatch():
    score = np.eye(12, dtype=np.float32)[:4]
    audio = np.vstack([score[0], score[1], np.roll(score[2], 1), score[2], score[3]])
    mapping, cost = dtw_map(score, audio, reject=0.4)
    assert mapping[0] == 0
    assert mapping[1] == 1
    assert mapping[3] == 4
    assert cost >= 0


def test_exact_pitch_attack_matching_and_negative_control():
    mapping = np.arange(4)
    score = [(0.0, 0.1, 60), (0.2, 0.1, 62)]
    native = [(0.01, 60), (0.21, 62)]
    assert attack_metrics(mapping, score, native)["f1"] == 1
    wrong = [(a, d, p + 1) for a, d, p in score]
    assert attack_metrics(mapping, wrong, native)["hits"] == 0
