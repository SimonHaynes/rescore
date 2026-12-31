import numpy as np
import pytest

from benchmarks.bsed import is_test, recordings, reference, scores


def test_performance_groups(tmp_path):
    audio = tmp_path / "02_Audio/wav_44100_440Hz"
    audio.mkdir(parents=True)
    for i in range(1, 21):
        for version in range(1, 6):
            (audio / f"BSED-{i:02d}_{version}_excerpt.wav").touch()
    files = recordings(tmp_path)
    assert len(files) == 100
    assert {p.name[5:7] for p in files if is_test(p)} == {
        "09",
        "10",
        "13",
        "14",
        "17",
        "18",
    }
    files[0].unlink()
    with pytest.raises(ValueError):
        recordings(tmp_path)


def test_note_level_alignment_and_unison(tmp_path):
    annotations = tmp_path / "03_NoteAnnotations/Note-Level-Alignment"
    annotations.mkdir(parents=True)
    (annotations / "sample.csv").write_text(
        "instrument;pitch;start_sec;end_sec\n"
        "Violin;60;0.009;0.05\n"
        "Flute;60;0.026;0.07\n"
        "French Horn;48;0;0.18\n"
        "Timpani;40;0;0.1\n"
    )
    roll = reference(tmp_path, "sample.wav", 10, 0.01)
    expected = np.zeros((10, 76, 4), np.uint8)
    expected[1:7, 36, 0] = 1
    expected[1:5, 36, 1] = 1
    expected[3:7, 36, 2] = 1
    expected[:, 24, [0, 3]] = 1
    np.testing.assert_array_equal(roll, expected)
    assert all(v == 1 for v in scores(roll, roll, 0.01).values())
    other = roll.copy()
    other[:, 24, 3] = 0
    other[:, 24, 2] = 1
    result = scores(roll, other, 0.01)
    assert result["f1"] == 1
    assert result["family_note_f1"] == pytest.approx(2 / 3)
    assert result["family_f1"] == pytest.approx(8 / 18)


def test_one_to_one_attack_and_release():
    truth = np.zeros((50, 76), bool)
    truth[:, 10] = True
    pred = np.zeros_like(truth)
    pred[:2, 10] = pred[4:30, 10] = True
    result = scores(truth, pred, 0.01)
    assert result["precision"] == 1
    assert result["recall"] == pytest.approx(28 / 50)
    assert result["onset_f1"] == pytest.approx(2 / 3)
    assert result["note_f1"] == 0
    pred[30:40, 10] = True
    assert scores(truth, pred, 0.01)["note_f1"] == pytest.approx(2 / 3)
    with pytest.raises(ValueError, match="binary"):
        scores(truth, pred * 0.9, 0.01)
