"""Check timing, stream continuity and harmonic context independently of the models."""

import numpy as np
import pytest
import soundfile as sf

from rescore.arranger.templates import arrange, plan
from rescore.transcriber.audio import RATE
from rescore.transcriber.audition import audition, inspect_bars
from rescore.transcriber.harmony import progression
from rescore.transcriber.rhythm import decode_line, duration_costs
from rescore.transcriber.structure import refine, repeats


def test_metrical_learning_and_ambiguous_boundaries():
    # A pickup on the last eighth and a half note on beat one repeat across bars.
    seeds = [[16 * i + t, d, 60] for i in range(12) for t, d in [(0, 8), (14, 2)]]
    cost = duration_costs(seeds, 16)
    assert cost[0, 7] < cost[0, 1] and cost[14, 1] < cost[14, 7]
    values = np.zeros((16, 80))
    values[:9, 60] = 1
    values[8:, 62] = 1
    values[8, 60] += 0.03
    notes = decode_line(values, np.zeros_like(values), seeds, 16)
    assert notes == [[0, 8, 60], [8, 8, 62]]


def test_fast_passage_silence_and_cross_bar_ties():
    values = np.zeros((94, 80))
    for i, p in enumerate([60, 62, 64, 65]):
        values[i, p] = 2
    values[4:8, 0] = 2
    values[8:, 67] = 1
    onsets = np.zeros_like(values)
    onsets[12, 67] = 1
    line = decode_line(values, onsets, [], 16)
    assert [d for _, d, _ in line[:4]] == [1, 1, 1, 1]
    assert line[4:] == [[8, 4, 67], [12, 82, 67]]


def test_timbre_breaks_tie_between_equal_steps():
    v = np.zeros((8, 80))
    v[:4, 65] = 1
    v[4:, 63] = v[4:, 67] = 1
    partials = np.zeros((*v.shape, 2))
    partials[:, 65, 0] = partials[:, 67, 0] = partials[:, 63, 1] = 1
    assert decode_line(v, v * 0, [], 16, partials)[-1][2] == 67


def test_phrase_shift_and_weak_beat():
    strength = np.zeros((4 * 27, 109))
    for j in [0, 13]:
        for i, p in enumerate([60, 67, 64, 63, 71, 66, 61, 62, 69]):
            strength[(i + j) * 4 : (i + j + 1) * 4, p] = 1
    where, weight = repeats(strength, 4)
    assert where[4] == 17 and weight[4] > 0.9
    # A one-tick passing tone does not change a stable harmony.
    s = np.zeros((16, 109))
    s[:, [48, 64, 67]] = 0.75
    s[6, 66] = 1
    sheet = {
        "bars": [{"chords": [[0, 0, "maj", 0]]}],
        "meter": 4,
        "fifths": 0,
        "changes": [],
    }
    progression(sheet, s, [[0, 16, 48]], np.arange(4), np.zeros(4))
    assert sheet["bars"][0]["chords"] == [[0, 0, "maj", 0]]


def test_three_lines_and_bass_hand_off(tmp_path):
    sheet = {
        "title": "Trio",
        "bars": [
            {"time": i * 2, "chords": [[0, 0, "maj", 0]], "energy": 1, "melody": []}
            for i in range(2)
        ],
        "meter": 4,
        "bpm": 120,
        "mode": "major",
        "fifths": 0,
        "changes": [],
        "beats": list(np.arange(9) * 0.5),
        "detector": "structured",
    }
    s = np.zeros((32, 109))
    s[:16, 36] = s[16:, 40] = 0.7
    s[:, 64] = 0.65
    tune = [[i * 8, 8, p] for i, p in enumerate([72, 74, 76, 77])]
    h = s * 0.6
    for t, d, p in tune:
        s[t : t + d, p] = 0.82
        h[t : t + d, p] = 1
    refine(sheet, tune, s, s * 0, h, None, None)
    assert [b["bass"][0][-1] for b in sheet["bars"]] == [36, 40]
    assert sheet["bars"][0]["response"] == [[0, 32, 64]]
    assert inspect_bars(sheet, (2, 2))[0]["response_held"] == [16, 64]
    layout = plan(sheet)
    notes = arrange(sheet, layout)["parts"]["bn"]["notes"]
    assert [p % 12 for t, d, p in notes] == [0, 4]
    audio = tmp_path / "source.wav"
    sf.write(audio, 0.1 * np.sin(np.arange(RATE * 4) * 0.1), RATE)
    for voice in ["bass", "response", "all"]:
        output = tmp_path / (voice + ".wav")
        audition(sheet, audio, output, (2, 2), voice)
        data, _ = sf.read(output)
        assert data[:, 1].std() > 0.01
    with pytest.raises(ValueError, match="no missing"):
        audition(sheet, audio, output, None, "missing")
