import numpy as np
import pytest

from rescore.transcriber.audio import RATE
from rescore.transcriber.harmonics import isolate


def _tone(pitch, length=2.0, amplitude=0.25):
    t = np.arange(round(length * RATE), dtype=np.float32) / RATE
    fundamental = 440.0 * 2 ** ((pitch - 69) / 12)
    signal = np.zeros_like(t)
    for harmonic in range(1, 5):
        signal += amplitude / harmonic * np.sin(2 * np.pi * fundamental * harmonic * t)
    return signal


def _sheet(bass=45, melody=74):
    return {
        "meter": 4,
        "bpm": 120,
        "beats": [0.0, 0.5, 1.0, 1.5, 2.0],
        "bars": [
            {
                "bass": [[0, 16, bass]],
                "melody": [[0, 16, melody]],
                "response": [],
            }
        ],
    }


def _amplitude(signal, pitch):
    frequency = 440.0 * 2 ** ((pitch - 69) / 12)
    t = np.arange(len(signal), dtype=np.float64) / RATE
    window = np.hanning(len(signal))
    return (
        abs(np.dot(signal * window, np.exp(-2j * np.pi * frequency * t)))
        * 2
        / window.sum()
    )


def _db_ratio(signal, numerator_pitch, denominator_pitch):
    return 20 * np.log10(
        (_amplitude(signal, numerator_pitch) + 1e-12)
        / (_amplitude(signal, denominator_pitch) + 1e-12)
    )


def test_isolate_bass_and_melody_and_reconstructs_mix():
    bass, melody = _tone(45), _tone(74)
    mixed = bass + melody
    sheet = _sheet()

    bass_stem = isolate(mixed, sheet, "bass")
    melody_stem = isolate(mixed, sheet, "melody")
    accompaniment = isolate(mixed, sheet, "accompaniment")

    assert bass_stem.shape == mixed.shape
    assert melody_stem.shape == mixed.shape
    assert accompaniment.shape == mixed.shape
    assert all(np.isfinite(x).all() for x in (bass_stem, melody_stem, accompaniment))
    bass_improvement = _db_ratio(bass_stem, 45, 74) - _db_ratio(mixed, 45, 74)
    melody_improvement = _db_ratio(melody_stem, 74, 45) - _db_ratio(mixed, 74, 45)
    assert bass_improvement > 3
    assert melody_improvement > 3
    np.testing.assert_allclose(melody_stem + accompaniment, mixed, atol=1e-6)


def test_isolate_requires_requested_voice_notes():
    with pytest.raises(ValueError, match="No response notes"):
        isolate(_tone(45) + _tone(74), _sheet(), "response")


def test_isolate_octave_pair_with_shared_harmonics_is_finite():
    mixed = _tone(45) + _tone(57)
    result = isolate(mixed, _sheet(bass=45, melody=57), "bass")
    assert result.shape == mixed.shape
    assert np.isfinite(result).all()


def test_cli_preserves_sources_and_checks_recording(tmp_path):
    import json

    import soundfile as sf

    from rescore.cli import execute, parser
    from rescore.transcriber.recognition import audio_id

    source = tmp_path / "audio.wav"
    sf.write(source, _tone(45) + _tone(74), RATE)
    sheet = tmp_path / "guide.json"
    sheet.write_text(json.dumps(dict(_sheet(), audio_sha256=audio_id(source))))
    args = parser().parse_args(
        ["isolate", str(sheet), "--audio", str(source), "-o", str(source)]
    )
    with pytest.raises(ValueError, match="separate output"):
        execute(args)
    args.output = tmp_path / "bass.wav"
    assert execute(args)["seconds"] == 2
    assert sf.info(args.output).subtype == "FLOAT"
    sf.write(source, _tone(70), RATE)
    with pytest.raises(ValueError, match="does not match"):
        execute(args)
