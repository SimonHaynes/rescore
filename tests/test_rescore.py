import json
import xml.etree.ElementTree as ET

import music21 as m21
import numpy as np
import pytest
import soundfile as sf

from rescore.arranger.templates import arrange, plan
from rescore.cli import execute, parser
from rescore.arranger.instruments import ENSEMBLES, LEVELS, PARTS
from rescore.arranger.musicxml import export
from rescore.arranger.review import review, revise
from rescore.transcriber.lead_sheet import analyze


@pytest.fixture
def sheet():
    bars = []
    for i in range(24):
        root = (0, 5, 7, 0)[i % 4]
        bars.append(
            {
                "energy": 0.75,
                "chords": [[0, root, "maj", root]],
                "melody": [
                    [0, 4, 60 + root],
                    [4, 2, 64 + root],
                    [6, 1, 65 + root],
                    [7, 9, 67 + root],
                ],
                "response": [[4, 8, 52 + root]],
            }
        )
    return {
        "title": "Test & variation",
        "bars": bars,
        "meter": 4,
        "bpm": 144,
        "mode": "major",
        "fifths": 0,
    }


@pytest.mark.parametrize("ensemble", ENSEMBLES)
@pytest.mark.parametrize("level", LEVELS)
def test_parts(sheet, ensemble, level, tmp_path):
    layout = plan(sheet, ensemble, level)
    score = revise(arrange(sheet, layout))
    assert set(score["parts"]) == set(ENSEMBLES[ensemble])
    expected_lead = {
        "wind-quintet": "fl",
        "brass-quintet": "t1",
        "orchestra": "v1",
        "piano": "rh",
    }[ensemble]
    for section in layout["sections"]:
        assert list(section["roles"].values()).count("lead") == 1
        assert section["roles"][expected_lead] == "lead"
        assert not any(role in {"answer", "echo"} for role in section["roles"].values())
    assert score["bpm"] == {"advanced": 144, "intermediate": 126, "beginner": 92}[level]
    result = review(score)
    assert not result["errors"]
    for key, part in score["parts"].items():
        assert result["parts"][key]["distinct_pitches"] >= 3
        low, high = PARTS[key].limits(level)
        for t, d, p in part["notes"]:
            assert low <= p <= high
            assert t % LEVELS[level] == d % LEVELS[level] == 0
    path = tmp_path / "test.musicxml"
    export(score, path)
    root = ET.parse(path)
    assert len(root.findall("part")) == (
        1 if ensemble == "piano" else len(ENSEMBLES[ensemble])
    )
    if ensemble == "piano":
        signs = root.findall("part/measure[@number='1']/direction")
        assert [
            m.findtext("staff")
            for m in signs
            if m.find("direction-type/dynamics") is not None
        ] == ["1", "2"]
    for part in root.findall("part"):
        assert len(part.findall("measure")) == 24
        for bar in part.findall("measure"):
            duration = sum(
                int(n.findtext("duration"))
                for n in bar.findall("note")
                if n.find("chord") is None
            )
            assert duration == (32 if ensemble == "piano" else 16)
            if ensemble == "piano":
                assert bar.findtext("backup/duration") == "16"
                assert {n.text for n in bar.findall("note/staff")} == {"1", "2"}


@pytest.mark.parametrize("ensemble", ENSEMBLES)
def test_round_trip_concert_pitch(sheet, tmp_path, ensemble):
    sheet["bars"] = sheet["bars"][:2]
    sheet["bars"][0]["melody"] = [[0, 20, 67]]
    sheet["bars"][1]["melody"] = [[4, 12, 69]]
    score = arrange(sheet, plan(sheet, ensemble))
    path = tmp_path / "test.musicxml"
    export(score, path)
    read = m21.converter.parse(path, forceSource=True).toSoundingPitch()
    assert len(read.parts) == len(score["parts"])
    for key, part in zip(score["parts"], read.parts, strict=True):
        assert part.duration.quarterLength == 8
        source = score["parts"][key]["notes"]
        # Include ties, chords and both piano staves. Compare every sounding tick.
        expected = sorted((p, i) for t, d, p in source for i in range(t, t + d))
        actual = sorted(
            (pitch.midi, i)
            for note in part.flatten().notes
            for pitch in note.pitches
            for i in range(
                int(note.offset * 4), int((note.offset + note.quarterLength) * 4)
            )
        )
        assert actual == expected


def test_checks_and_octave_repair(sheet, tmp_path):
    score = arrange(sheet, plan(sheet))
    score["parts"]["fl"]["notes"] = [[0, 4, 60], [4, 4, 91]]
    assert any("leap" in w for w in review(score)["warnings"])
    edited = revise(score)
    assert not any("fl bar 1 leap" in w for w in review(edited)["warnings"])
    assert edited["parts"]["fl"]["notes"][1][2] % 12 == 91 % 12
    score["parts"]["fl"]["notes"].append([5, 4, 32])
    assert len(review(score)["errors"]) >= 2
    with pytest.raises(ValueError):
        export(score, tmp_path / "bad.xml")


def test_mp3_to_score(tmp_path):
    source = tmp_path / "Scale.mp3"
    pitches = [60, 62, 64, 65, 67, 69, 71, 72]
    t = np.arange(11025) / 22050
    envelope = np.minimum(1, t * 40) * np.minimum(1, (0.5 - t) * 20)
    audio = np.concatenate(
        [
            0.5 * np.sin(2 * np.pi * 440 * 2 ** ((p - 69) / 12) * t) * envelope
            for p in pitches
        ]
    )
    sf.write(source, audio, 22050)
    target = tmp_path / "scale.musicxml"
    report = execute(
        parser().parse_args(
            ["run", str(source), "--tracker", "local", "-o", str(target)]
        )
    )
    assert report["ability"] == "advanced" and report["ensemble"] == "wind-quintet"
    assert report["bars"] == 2 and abs(report["bpm"] - 120) < 3
    data = json.loads((tmp_path / "scale.work/sheet.json").read_text())
    assert [p for b in data["bars"] for _, _, p in b["melody"]] == pitches
    assert ET.parse(target).getroot().tag == "score-partwise"


def test_silence(tmp_path):
    path = tmp_path / "silence.mp3"
    sf.write(path, np.zeros(22050), 22050)
    with pytest.raises(ValueError, match="audible"):
        analyze(path, tracker="local")


def test_tool_chain_with_selected_lead(sheet, tmp_path):
    src = tmp_path / "sheet.json"
    src.write_text(json.dumps(sheet))
    layout = tmp_path / "layout.json"
    draft = tmp_path / "draft.json"
    edited = tmp_path / "edited.json"
    target = tmp_path / "export.musicxml"

    def tool(*args):
        return execute(parser().parse_args(list(map(str, args))))

    tool("plan", src, "-e", "wind-quintet", "--lead", "cl", "-o", layout)
    assignments = json.loads(layout.read_text())
    assert all(section["roles"]["cl"] == "lead" for section in assignments["sections"])
    tool("arrange", src, "--plan", layout, "-o", draft)
    data = json.loads(draft.read_text())
    assert [(t, p % 12) for t, d, p in data["parts"]["cl"]["notes"][:4]] == [
        (0, 0),
        (4, 4),
        (6, 5),
        (7, 7),
    ]
    tool("revise", draft, "-o", edited)
    assert tool("review", edited)["errors"] == []
    tool("export", edited, "-o", target)
    assert ET.parse(target).findtext("part-list/score-part/part-name") == "Flute"


def test_waltz_and_meter_override(sheet, tmp_path):
    for bar in sheet["bars"]:
        bar["melody"] = [[0, 12, 67]]
    sheet["meter"] = 3
    sheet["changes"] = [{"bar": 9, "fifths": -2, "mode": "major"}]
    score = arrange(sheet, plan(sheet))
    target = tmp_path / "waltz.musicxml"
    export(score, target)
    root = ET.parse(target)
    assert root.findtext("part/measure/attributes/time/beats") == "3"
    assert root.findtext("part/measure[@number='9']/attributes/key/fifths") == "-2"
    assert root.find(".//staccato") is not None


def test_rests_and_tempo_override(tmp_path):
    audio = tmp_path / "pickup.mp3"
    samples = np.sin(2 * np.pi * 440 * np.arange(22050 * 3) / 22050)
    sf.write(audio, np.concatenate([np.zeros(11025), samples * 0.4]), 22050)
    data = analyze(audio, meter=3, bpm=90, downbeat=1.16667)
    assert data["tracker"] == "fixed" and data["meter"] == 3 and data["bpm"] == 90
    assert abs(data["bars"][1]["time"] - 1.167) < 0.02
    assert data["pickup"] in (7, 8, 9)
    with pytest.raises(ValueError, match="Downbeat"):
        analyze(audio, bpm=90, downbeat=60)


@pytest.mark.parametrize(("ensemble", "key"), [("piano", "rh"), ("orchestra", "v1")])
def test_one_lead_across_phrases(sheet, ensemble, key):
    sheet["bars"] = sheet["bars"][:8]
    for bar in sheet["bars"]:
        bar["melody"] = []
        bar["response"] = [[0, 8, 66], [8, 8, 68]]
        bar["chords"] = [[0, 0, "maj", 0]]
    sheet["bars"][3]["melody"] = [[8, 32, 79]]
    score = arrange(sheet, plan(sheet, ensemble))
    tune = score["parts"][key]["notes"]
    assert len(tune) == 1 and tune[0][:2] == [56, 32] and tune[0][2] % 12 == 7
    for player, part in score["parts"].items():
        if player != key:
            assert all(p % 12 in (0, 4, 7) for _, _, p in part["notes"])


def test_unsupported_lead_and_changing_lead(sheet):
    with pytest.raises(ValueError, match="Choose a lead"):
        plan(sheet, "piano", lead="fl")
    layout = plan(sheet)
    roles = layout["sections"][1]["roles"]
    roles["fl"], roles["cl"] = roles["cl"], roles["fl"]
    with pytest.raises(ValueError, match="same lead"):
        arrange(sheet, layout)
