import numpy as np
import soundfile as sf

from benchmarks.phenicx import load


def test_phenicx_sums_unequal_stems_and_ignores_original_score(tmp_path):
    audio = tmp_path / "audio" / "mozart"
    labels = tmp_path / "annotations" / "mozart"
    for folder in (audio, labels):
        folder.mkdir(parents=True)
    sf.write(audio / "horn1.wav", np.ones(22050) * 0.25, 22050)
    sf.write(audio / "horn2.wav", np.ones(11025) * 0.25, 22050)
    (labels / "horn.txt").write_text("0.1,0.3,F#3\n0.3,0.6,Bb3\n")
    (labels / "horn_o.txt").write_text("0.1,0.2,C4\n")
    x, notes = load("mozart", tmp_path)
    assert notes == [(0.1, 0.3, 54), (0.3, 0.6, 58)]
    assert np.allclose(x[:11025], 0.8) and np.allclose(x[11025:], 0.4)


def test_separation_guide_preserves_real_time_across_bars(tmp_path, monkeypatch):
    from rescore.transcriber.harmonics import STEP, _activity
    from benchmarks import real_stems

    monkeypatch.setattr(real_stems, "ROOT", tmp_path)
    directory = tmp_path / "annotations" / "mozart"
    directory.mkdir(parents=True)
    for group in real_stems.ROLES.values():
        (directory / f"{group}.txt").write_text("0.25,1.25,C4\n")
    sheet = real_stems._sheet("mozart")
    guide = _activity(sheet, "melody", 100)
    t = np.flatnonzero(guide[:, 60 - 24] > 0.5)
    assert abs(t[0] * STEP - 0.25) <= STEP
    assert abs((t[-1] + 1) * STEP - 1.25) <= STEP
