import json
import xml.etree.ElementTree as ET

import pytest

from rescore import cli
from rescore.score.partscore import export
from rescore.score.engraving import _respell
from benchmarks.written_xml import audit


BAR = 192


def _scale(*, pickup=False, program=73):
    first = BAR - 24 if pickup else 0
    opening_bar, middle_bar, final_bar = (0, 1, 2) if pickup else (1, 2, 3)
    lines = [[[first + i * BAR, 24, 60 + 2 * i] for i in range(3)]]
    return {
        "title": "Engraving scale",
        "bars": 3,
        "beats": 4,
        "beat_type": 4,
        "divisions": 48,
        "pickup_ticks": 24 if pickup else None,
        "bpm": 96,
        "fifths": 0,
        "mode": "major",
        "changes": [],
        "rehearsals": [(0, "A"), (1, "B"), (2, "C")]
        if pickup
        else [(1, "A"), (3, "C")],
        "instructions": [(1, "First phrase")],
        "fermatas": [final_bar],
        "parts": [
            {
                "id": "scale",
                "name": "Scale",
                "program": program,
                "lines": lines,
                "instructions": [(final_bar, "hold the final note")],
                "dynamics": [[opening_bar, "mp"], [middle_bar, "f", 24]],
                "slurs": [[opening_bar, final_bar]],
                "hairpins": [[middle_bar, final_bar, "crescendo"]],
                "tremolo": [middle_bar],
                "breaths": [middle_bar],
            }
        ],
        "engraving": True,
    }


def _by_number(part):
    return {int(m.get("number")): m for m in part.findall("measure")}


@pytest.mark.parametrize("pickup", [False, True])
def test_optional_markings_keep_note_events_and_print_rehearsal_bars(tmp_path, pickup):
    data = _scale(pickup=pickup)
    path = tmp_path / f"scale-{pickup}.musicxml"
    export(data, path)
    root = ET.parse(path).getroot()
    part = root.find("part")
    measures = _by_number(part)
    opening_bar, middle_bar, final_bar = (0, 1, 2) if pickup else (1, 2, 3)

    if pickup:
        assert measures[0].get("implicit") == "yes"
        expected_rehearsals = {0: "A", 1: "B", 2: "C"}
    else:
        assert all(m.get("implicit") is None for m in measures.values())
        expected_rehearsals = {1: "A", 3: "C"}
    actual_rehearsals = {
        number: measure.findtext("direction/direction-type/rehearsal")
        for number, measure in measures.items()
        if measure.find("direction/direction-type/rehearsal") is not None
    }
    assert actual_rehearsals == expected_rehearsals

    assert measures[1].findtext("direction/direction-type/words") == "First phrase"
    assert (
        measures[final_bar].findtext("direction/direction-type/words")
        == "hold the final note"
    )
    assert measures[middle_bar].find("direction/direction-type/dynamics/f") is not None
    assert (
        measures[opening_bar].find("direction/direction-type/dynamics/mp") is not None
    )
    wedges = measures[middle_bar].findall("direction/direction-type/wedge")
    assert [w.get("type") for w in wedges] == ["crescendo"]
    assert (
        measures[final_bar].find("direction/direction-type/wedge").get("type") == "stop"
    )
    assert measures[opening_bar].find(".//notations/slur").get("type") == "start"
    assert measures[final_bar].find(".//notations/slur").get("type") == "stop"
    assert measures[middle_bar].find(".//notations/ornaments/tremolo").text == "3"
    assert (
        measures[middle_bar].find(".//notations/articulations/breath-mark") is not None
    )
    assert measures[final_bar].find(".//notations/fermata").get("type") == "upright"

    report = audit(path, data)
    assert report["exact_fraction"] == 1
    assert report["warnings"] == []
    assert report["errors"] == []


def test_percussion_markings_include_single_line_staff_midi_and_x_heads(tmp_path):
    data = _scale(program=115)
    data["parts"][0]["unpitched"] = 56
    path = tmp_path / "percussion.musicxml"
    export(data, path)
    root = ET.parse(path).getroot()
    part = root.find("part")
    midi = root.find("part-list/score-part/midi-instrument")

    assert midi.findtext("midi-channel") == "10"
    assert midi.findtext("midi-unpitched") == "56"
    assert midi.find("midi-program") is None
    assert part.findtext("measure/attributes/clef/sign") == "percussion"
    assert part.findtext("measure/attributes/staff-details/staff-lines") == "1"
    notes = part.findall("measure/note[unpitched]")
    assert notes
    assert all(note.findtext("notehead") == "x" for note in notes)
    assert all(note.find("unpitched/display-step") is not None for note in notes)
    assert all(note.find("unpitched/display-octave") is not None for note in notes)

    report = audit(path, data)
    assert report["exact_fraction"] == 1
    assert report["warnings"] == []
    assert report["errors"] == []


@pytest.mark.parametrize(
    "updates, message",
    [
        ({"dynamics": [[1, "loud"]]}, "Unsupported dynamic"),
        ({"hairpins": [[1, 1, "crescendo"]]}, "Hairpins need increasing"),
        ({"hairpins": [[1, 3, "steady"]]}, "Hairpins need increasing"),
    ],
)
def test_malformed_dynamics_and_hairpins_are_rejected(tmp_path, updates, message):
    data = _scale()
    data["parts"][0].update(updates)
    with pytest.raises(ValueError, match=message):
        export(data, tmp_path / "invalid.musicxml")


def test_cli_export_reexports_written_json_with_optional_markings(tmp_path):
    data = _scale(pickup=True)
    source = tmp_path / "score.json"
    output = tmp_path / "score.musicxml"
    source.write_text(json.dumps(data), encoding="utf-8")
    args = cli.parser().parse_args(["export", str(source), "-o", str(output)])

    report = cli.execute(args)

    assert report["output"] == str(output)
    assert (
        _by_number(ET.parse(output).getroot().find("part"))[0].get("implicit") == "yes"
    )
    checked = audit(output, data)
    assert checked["exact_fraction"] == 1
    assert checked["warnings"] == []


def _silent_bars_score():
    return {
        "title": "Multi-rest scale",
        "bars": 11,
        "beats": 4,
        "beat_type": 4,
        "divisions": 48,
        "pickup_ticks": 24,
        "bpm": 96,
        "tempo_marks": [[6, 88]],
        "fifths": 0,
        "mode": "major",
        "changes": [{"bar": 4, "fifths": 1, "mode": "major"}],
        "rehearsals": [(2, "B")],
        "fermatas": [8],
        "multi_rests": True,
        "engraving": True,
        "parts": [
            {
                "id": "scale",
                "name": "Scale",
                "program": 73,
                "lines": [[[168, 24, 60], [192, 24, 62]]],
            }
        ],
    }


def test_silent_bars_group_and_restart_at_rehearsal_tempo_and_signature(tmp_path):
    data = _silent_bars_score()
    path = tmp_path / "multi-rest.musicxml"
    export(data, path)
    root = ET.parse(path).getroot()
    part = root.find("part")
    measures = _by_number(part)

    multi_rests = {
        number: int(node.text)
        for number, measure in measures.items()
        for node in measure.findall("attributes/measure-style/multiple-rest")
    }
    assert multi_rests == {2: 2, 4: 2, 6: 2, 9: 2}
    assert measures[2].find("direction/direction-type/rehearsal").text == "B"
    assert measures[4].find("attributes/key") is not None
    assert measures[6].find("direction/sound[@tempo='88.0']") is not None
    assert measures[8].find(".//notations/fermata") is not None
    assert measures[8].find("attributes/measure-style/multiple-rest") is None

    assert list(measures) == list(range(11))
    assert [int(m.findtext("note/duration")) for m in measures.values()] == [
        24,
        24,
        *([192] * 9),
    ]
    report = audit(path, data)
    assert report["exact_fraction"] == 1
    assert report["warnings"] == []
    assert report["errors"] == []


def test_multi_rests_are_not_joined_across_parts(tmp_path):
    data = _silent_bars_score()
    data["parts"].append(
        {
            "id": "second",
            "name": "Second line",
            "program": 68,
            "lines": [[[168, 24, 55], [192, 24, 57]]],
        }
    )
    path = tmp_path / "full-score.musicxml"
    export(data, path)
    root = ET.parse(path).getroot()

    assert root.findall(".//multiple-rest") == []
    report = audit(path, data)
    assert report["exact_fraction"] == 1
    assert report["warnings"] == []
    assert report["errors"] == []


def test_silent_eighth_pickup_keeps_its_individual_rest(tmp_path):
    data = _silent_bars_score()
    data["bars"] = 3
    data["changes"] = []
    data["tempo_marks"] = []
    data["rehearsals"] = []
    data["fermatas"] = []
    data["parts"][0]["lines"] = [[[192, 24, 60]]]
    path = tmp_path / "silent-pickup.musicxml"
    export(data, path)
    root = ET.parse(path).getroot()
    pickup = _by_number(root.find("part"))[0]
    rest = pickup.find("note/rest")

    assert pickup.get("implicit") == "yes"
    assert rest is not None
    assert int(pickup.findtext("note/duration")) == 24  # one eighth at 48 divisions
    assert pickup.findtext("note/type") == "eighth"
    assert pickup.find("attributes/measure-style/multiple-rest") is None
    report = audit(path, data)
    assert report["exact_fraction"] == 1
    assert report["warnings"] == []


def test_respell_allows_enharmonic_equivalent_but_rejects_pitch_change():
    measure = ET.Element("measure")
    note = ET.SubElement(measure, "note")
    pitch = ET.SubElement(note, "pitch")
    ET.SubElement(pitch, "step").text = "C"
    ET.SubElement(pitch, "octave").text = "4"

    _respell(measure, "C", "B#")
    assert note.findtext("pitch/step") == "B"
    assert note.findtext("pitch/alter") == "1"
    assert note.findtext("pitch/octave") == "3"
    with pytest.raises(ValueError, match="would change pitch"):
        _respell(measure, "B#", "C#")


def test_anchor_slurs_wedges_and_player_page_turn(tmp_path):
    data = _scale()
    part = data["parts"][0]
    part.update(slurs=[[1, 1, 0, 1], [1, 2, 2, 0]],
                hairpins=[[1, 2, "crescendo", 24, 72]],
                page_turns=[2], keyless=True)
    part["lines"][0][:1] = [[0, 24, 60], [24, 24, 62], [96, 24, 64]]
    path = tmp_path / "phrases.musicxml"
    export(data, path)
    root = ET.parse(path)
    assert not root.findall(".//key")
    assert root.find('part/measure[@number="2"]/print').get("new-page") == "yes"
    assert [n.get("type") for n in root.findall(".//slur")] == ["start", "stop", "start", "stop"]
    wedges = [d for d in root.findall(".//direction") if d.find(".//wedge") is not None]
    assert [d.findtext("offset") for d in wedges] == ["24", "72"]
    assert audit(path, data)["exact_fraction"] == 1
    part["slurs"] = [[1, 1, 2, 0]]
    with pytest.raises(ValueError, match="Empty slur"):
        export(data, path)


def test_cli_review_uses_list_of_parts(tmp_path):
    data = _scale()
    path = tmp_path / "score.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    result = cli.execute(cli.parser().parse_args(["review", str(path)]))
    assert result["errors"] == []
    assert result["parts"]["Scale"]["unique_pitches"] == 3
