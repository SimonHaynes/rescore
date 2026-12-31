import json
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf

from rescore.transcriber.audio import RATE
from rescore.cli import execute, parser
from rescore.transcriber.consensus import _chord, combine
from rescore.transcriber.recognition import _windows
from rescore.transcriber.salience import foreground, harmonic_salience
from rescore.transcriber.lead_sheet import _path


def test_harmonic_votes_and_solo_register():
    t = np.arange(RATE) / RATE
    # A missing fundamental still receives votes from its partials.
    y = sum(np.sin(2 * np.pi * 440 * h * t) for h in (2, 3, 4, 5)).astype("float32")
    peaks = harmonic_salience(y, 86)
    assert peaks.shape == (86, 109)
    assert peaks[40, 69] > 0.8
    strength = np.zeros_like(peaks)
    strength[:, 43] = 0.76
    assert set(_path(*foreground(peaks, strength, strength))) == {43}
    strength[:] = 0
    assert set(_path(*foreground(peaks, strength, strength))) == {0}


def test_motion_over_pedal():
    notes = np.zeros((16, 109))
    notes[:, 72] = 0.8
    peaks = np.zeros_like(notes)
    peaks[:, 72] = 1
    target = [67, 69, 71, 74]
    for i, p in enumerate(target):
        notes[i * 4 : i * 4 + 4, p] = 0.68
        peaks[i * 4 : i * 4 + 4, p] = 0.94
    track = _path(*foreground(peaks, notes, np.zeros_like(notes)))
    assert list(track) == list(np.repeat(target, 4))


def test_consensus_keeps_only_supported_notes():
    sheet = {
        "beats": list(np.arange(9) * 0.5),
        "meter": 4,
        "bars": [
            {"chords": [[0, 0, "maj", 0]], "energy": 0.8, "melody": [[0, 16, 60]]}
            for _ in range(2)
        ],
    }
    events = [
        {
            "time": i * 0.5 + 0.08,
            "values": {
                "rhythm": {"eighth_position": 2 * (i % 4)},
                "melody": [
                    {
                        "pitch": 67 if i < 4 else 71,
                        "track": 1,
                        "end_time": (i + 1) * 0.5 + 0.08,
                    }
                ],
            },
        }
        for i in range(8)
    ]
    strength = np.zeros((32, 109))
    strength[:, 60] = 0.6
    strength[:16, 67] = 0.75
    combine(sheet, events, strength, strength)
    assert sheet["bars"][0]["melody"] == [[4 * i, 4, 67] for i in range(4)]
    assert sheet["bars"][1]["melody"] == [[0, 16, 60]]
    first, second = sheet["detection"]["decisions"]
    assert first["alternative"] == [[0, 16, 60]]
    assert "weak pitch support" in second["flags"]
    assert _chord("Bb:min/b3") == (10, "min", 1)
    assert _chord("N") is None


def test_model_window_boundaries():
    def transcribe(samples, **kwargs):
        return {
            "events": [
                {"time": n, "values": {"melody": [{"end_time": n + 0.5}]}}
                for n in range(len(samples) // 24000)
            ]
        }

    model = SimpleNamespace(
        hparams=SimpleNamespace(), config=SimpleNamespace(), transcribe=transcribe
    )
    events = list(_windows(model, np.zeros(24000 * 92)))
    assert [e["time"] for e in events] == list(range(92))
    assert all(e["values"]["melody"][0]["end_time"] == e["time"] + 0.5 for e in events)


def test_audition_held_note_inspection_and_wrong_audio(tmp_path):
    audio = tmp_path / "source.wav"
    src = tmp_path / "sheet.json"
    out = tmp_path / "check.wav"
    y = 0.2 * np.sin(np.arange(4 * RATE) * 2 * np.pi * 330 / RATE)
    sf.write(audio, y, RATE)
    sheet = {
        "meter": 4,
        "bpm": 120,
        "beats": list(np.arange(9) * 0.5),
        "bars": [
            {"time": 0, "chords": [], "melody": [[12, 8, 69]]},
            {"time": 2, "chords": [], "melody": []},
        ],
    }
    src.write_text(json.dumps(sheet))

    def tool(*args):
        return execute(parser().parse_args(list(map(str, args))))

    bars = tool("inspect", src, "--bars", 2, 2)["bars"]
    assert bars[0]["held"] == [4, 69]
    tool("audition", src, "--audio", audio, "--bars", 2, 2, "-o", out)
    data, rate = sf.read(out)
    assert rate == RATE and data.shape == (2 * RATE, 2)
    assert np.allclose(data[:, 0], y[2 * RATE :], atol=0.0001)
    assert data[: RATE // 2, 1].max() > 0.1 and not data[RATE // 2 :, 1].any()
    with pytest.raises(ValueError, match="separate output"):
        tool("audition", src, "--audio", audio, "-o", audio)
    bad = tmp_path / "other.json"
    bad.write_text(json.dumps({"model": "other", "events": []}))
    with pytest.raises(ValueError, match="does not match"):
        tool("analyze", audio, "--events", bad, "-o", tmp_path / "new.json")


def test_noisy_intro_and_fragment():
    sheet = {
        "beats": list(np.arange(9) * 0.5),
        "meter": 4,
        "bars": [
            {"chords": [[0, 0, "maj", 0]], "energy": 0.5, "melody": [[0, 16, 60]]}
            for _ in range(2)
        ],
    }
    events = [
        {"time": at, "values": {"melody": [{"pitch": 77, "track": 0, "end_time": end}]}}
        for at, end in [(0, 2), (2, 2.125)]
    ]
    strength = np.zeros((32, 109))
    peaks = np.zeros_like(strength)
    peaks[:16, 72:96] = 0.9
    strength[16:, 77] = 0.8
    combine(sheet, events, strength, peaks)
    first, second = sheet["detection"]["decisions"]
    assert "broadband noise" in first["flags"]
    assert "isolated sixteenth against sustained line" in second["flags"]
    assert first["source"] == second["source"] == "hybrid"
