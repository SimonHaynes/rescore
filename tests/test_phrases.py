import numpy as np
import soundfile as sf

from rescore.transcriber import adaptive, phrases
from rescore.transcriber.audio import RATE
from rescore.transcriber.score_guide import align, guide_attacks


def test_transposed_phrase_provides_only_local_support():
    notes = np.zeros((16 * 9, 109))
    for bar, p in enumerate([51, 57, 58, 67, 62, 52, 53, 59, 60]):
        notes[bar * 16 : bar * 16 + 16, p] = 0.9
    match, shift, weight = phrases.related_bars(notes, 16)
    assert match[1] == 7 and shift[1] == -2 and weight[1] > 0.8
    notes[16, 57] = 0.32
    notes[17, 57] = 0
    updated, _ = phrases.borrow(notes, notes, 16, (match, shift, weight))
    assert 0.32 < updated[16, 57] < 0.9
    assert updated[17, 57] == 0


def test_joint_motion_and_repeat():
    x = np.zeros((16, 109))
    x[:, 40] = 0.9
    x[:, 60] = 0.85
    x[:, 74] = 1
    attacks = np.zeros_like(x)
    attacks[8, 40] = 0.96
    bass, inner = phrases.joint(
        x, x, attacks, [[0, 16, 74]], np.zeros((16, 12)), 16, None, ([], [])
    )
    assert bass == [[0, 8, 40], [8, 8, 40]]
    assert inner == [[0, 16, 60]]
    assert phrases.joint(
        x * 0, x * 0, attacks, [], np.zeros((16, 12)), 16, None, ([], [])
    ) == ([], [])


def test_native_pan_fallback_and_sign(tmp_path):
    x = np.sin(np.arange(RATE) * 440 * 2 * np.pi / RATE)
    path = tmp_path / "tone.wav"
    times = np.linspace(0, 1, 9)
    sf.write(path, x, RATE)
    assert phrases.spatial(path, times) is None
    sf.write(path, np.stack([x, 0.2 * x], axis=1), RATE)
    assert np.all(phrases.spatial(path, times)[:, 69] < -0.5)


def test_adaptive_recombination():
    audio = np.sin(np.arange(RATE) * 440 * 2 * np.pi / RATE).astype(np.float32)
    sheet = {"meter": 2, "beats": [0, 0.5, 1], "bars": [{"melody": [[0, 8, 69]]}]}
    stem = adaptive.isolate(audio, sheet, "melody")
    assert np.std(stem) > 0.2
    np.testing.assert_allclose(
        stem + adaptive.isolate(audio, sheet, "accompaniment"), audio, atol=1e-6
    )


def test_score_guide_requires_mutual_agreement():
    model = np.zeros((100, 76, 5))
    score = [(0.0, 0.5, 60), (0.5, 1.0, 64), (1.0, 2.0, 67)]
    detected = np.zeros(model.shape[:2], bool)
    for t, j in [(2, 36), (28, 40), (52, 43)]:
        model[t : t + 9, j, 0] = 1
        model[t, j, 3] = 1
        detected[t, j] = True
    out, report = guide_attacks(score, model, detected)
    assert report["accepted"] and report["used"] == 3 and out.sum() == 3
    bad = [(a, b, p - 2) for a, b, p in score]
    out, report = guide_attacks(bad, model, detected)
    assert not report["accepted"] and out is detected
    assert align([], model[:, :, 0], model[:, :, 3]) == ([], 0.0)


def test_consensus_merges_a_weak_repeat_but_keeps_silence_and_motion():
    original = [[0, 4, 40], [4, 12, 40], [18, 6, 40], [24, 8, 43]]
    second = [[0, 16, 40], [18, 6, 40], [24, 8, 43]]
    attacks = np.zeros((32, 109))
    assert phrases.consensus(original, second, attacks, 16) == second


def test_consensus_cannot_add_a_repeat_without_local_evidence():
    old = [[0, 48, 52]]
    new = [[i, 4, 52] for i in range(0, 48, 4)]
    a = np.zeros((48, 109))
    assert phrases.consensus(old, new, a, 16) == old
    a[20, 52] = 1.0
    assert phrases.consensus(old, new, a, 16) == [[0, 20, 52], [20, 28, 52]]


def test_consensus_drafts_require_identical_recording_and_melody():
    import pytest

    from benchmarks.consensus_drafts import combine

    sheet = {
        "audio_sha256": "A",
        "beats": [0, 1, 2],
        "meter": 2,
        "bars": [{"melody": [[0, 2, 60]], "chords": []}],
    }
    with pytest.raises(ValueError, match="recording"):
        combine(sheet, {**sheet, "audio_sha256": "B"})
    with pytest.raises(ValueError, match="Different lead"):
        combine(sheet, {**sheet, "bars": [{"melody": [], "chords": []}]})
