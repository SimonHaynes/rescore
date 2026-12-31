import numpy as np
import pytest
import soundfile as sf

from rescore.transcriber.audio import RATE
from rescore.transcriber.audition import audition, inspect_bars


def make_sheet():
    return {
        "meter": 4,
        "bpm": 120,
        "beats": list(np.arange(9) * 0.5),
        "bars": [
            {"time": 0.0, "chords": [], "melody": []},
            {"time": 2.0, "chords": [], "melody": []},
        ],
        "detected_parts": {
            "pitches": [[1.5, 2.5, 69, 0.9], [2.5, 3.5, 72, 0.8]],
            "strings": [[0.0, 4.0, 60, 1.0]],
            "woodwinds": [],
            "brass": [],
            "contour": [],
        },
    }


def test_part_audition_clips_to_selected_bars(tmp_path):
    sheet = make_sheet()
    source = tmp_path / "source.wav"
    sf.write(source, 0.02 * np.sin(np.arange(RATE * 4) * 0.1), RATE)
    output = tmp_path / "guide.wav"
    audition(sheet, source, output, (2, 2), "pitches")
    data, _ = sf.read(output)
    assert len(data) == RATE * 2
    assert np.max(np.abs(data[:, 1])) > 0


def test_inspect_includes_intersecting_original_notes(tmp_path):
    entries = inspect_bars(make_sheet(), (1, 2))
    assert entries[0]["detected_parts"]["pitches"] == [[1.5, 2.5, 69, 0.9]]
    assert entries[1]["detected_parts"]["pitches"] == [
        [1.5, 2.5, 69, 0.9],
        [2.5, 3.5, 72, 0.8],
    ]


def test_part_audition_requires_detected_voice(tmp_path):
    sheet = make_sheet()
    del sheet["detected_parts"]["brass"]
    with pytest.raises(ValueError, match="no brass"):
        audition(sheet, tmp_path / "source.wav", tmp_path / "guide.wav", voice="brass")
