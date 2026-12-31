import xml.etree.ElementTree as ET

import pytest

from rescore.score.partscore import export


def _score(**extra):
    return {
        "title": "Tempo test",
        "bars": 3,
        "beats": 4,
        "beat_type": 4,
        "bpm": 96,
        "fifths": 0,
        "mode": "major",
        "changes": [],
        "parts": [
            {"id": "one", "name": "Flute", "program": 73, "lines": [[]]},
            {"id": "two", "name": "Oboe", "program": 68, "lines": [[]]},
        ],
    } | extra


def _tempo_measures(path):
    root = ET.parse(path).getroot()
    part = root.find("part")
    return [
        (
            measure.findtext("direction/direction-type/metronome/per-minute"),
            [sound.get("tempo") for sound in measure.findall(".//sound[@tempo]")],
        )
        for measure in part.findall("measure")
    ]


def test_sparse_tempo_marks_use_only_marked_bar_starts(tmp_path):
    clock = [0.50, 0.51, 0.49, 0.52, 0.53, 0.51, 0.47, 0.48, 0.49, 0.50, 0.52, 0.54]
    score = _score(tempo_marks=[[2, 120]], beat_durations=clock)
    path = tmp_path / "sparse.musicxml"
    export(score, path)

    assert _tempo_measures(path) == [
        ("96.0", ["96.0"]),
        (None, []),
        ("120.0", ["120.0"]),
    ]
    root = ET.parse(path).getroot()
    assert len(root.findall("part[2]//direction")) == 0
    assert score["beat_durations"] == clock


def test_tempo_mark_at_zero_overrides_fallback_bpm(tmp_path):
    path = tmp_path / "initial.musicxml"
    export(_score(tempo_marks=[[0, 88], [1, 104]]), path)
    assert _tempo_measures(path) == [
        ("88.0", ["88.0"]),
        ("104.0", ["104.0"]),
        (None, []),
    ]


def test_no_tempo_marks_keeps_beat_level_playback(tmp_path):
    clock = [0.5] * 12
    path = tmp_path / "legacy.musicxml"
    export(_score(beat_durations=clock), path)
    root = ET.parse(path).getroot()
    first = root.find("part/measure")
    assert len(root.findall(".//direction-type/metronome")) == 1
    assert len(root.findall(".//sound[@tempo]")) == 13
    assert first.findtext("direction/direction-type/metronome/per-minute") == "96"


@pytest.mark.parametrize(
    "marks",
    [
        [[-1, 90]],
        [[3, 90]],
        [[1.0, 90]],
        [[1, 0]],
        [[1, float("nan")]],
        [[1, float("inf")]],
        [[1, 90], [1, 91]],
        [[1]],
    ],
)
def test_invalid_tempo_marks_are_rejected(tmp_path, marks):
    with pytest.raises(ValueError, match="tempo"):
        export(_score(tempo_marks=marks), tmp_path / "invalid.musicxml")


def test_invalid_fallback_tempo_is_rejected_when_bar_zero_is_implicit(tmp_path):
    with pytest.raises(ValueError, match="initial tempo"):
        export(
            _score(bpm=float("nan"), tempo_marks=[[1, 100]]),
            tmp_path / "invalid.musicxml",
        )


@pytest.mark.parametrize(
    "meter,bpm,unit,dot,rate",
    [
        ((3, 4), 333, "half", True, 111),
        ((2, 2), 178, "half", False, 89),
        ((6, 8), 108, "quarter", True, 72),
        ((3, 8), 52, "eighth", False, 104),
        ((4, 4), 88, "quarter", False, 88),
    ],
)
def test_conducting_unit_preserves_quarter_playback(tmp_path, meter, bpm, unit, dot, rate):
    from rescore.transcriber.score_clock import tempo_unit

    path = tmp_path / "conducting.musicxml"
    score = _score(
        divisions=48, beats=meter[0], beat_type=meter[1], bpm=bpm,
        tempo_marks=[[0, bpm]], tempo_unit=tempo_unit(*meter, bpm)
    )
    export(score, path)
    direction = ET.parse(path).find(".//direction")
    metro = direction.find(".//metronome")
    assert metro.findtext("beat-unit") == unit
    assert (metro.find("beat-unit-dot") is not None) == dot
    assert float(metro.findtext("per-minute")) == rate
    assert float(direction.find("sound").get("tempo")) == bpm


def test_invalid_tempo_unit_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="tempo unit"):
        export(_score(tempo_marks=[], tempo_unit="quaver"), tmp_path / "invalid.musicxml")
