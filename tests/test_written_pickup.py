import xml.etree.ElementTree as ET

import pytest

from rescore.score.partscore import export
from benchmarks.written_xml import audit, read_back


def score(parts, **extra):
    return {
        "title": "Pickup",
        "bars": 2,
        "beats": 4,
        "beat_type": 4,
        "divisions": 48,
        "bpm": 96,
        "fifths": 0,
        "mode": "major",
        "changes": [],
        "parts": parts,
        "pickup_ticks": 24,
    } | extra


def part(name, program, *lines, **extra):
    return {
        "id": name,
        "name": name,
        "program": program,
        "lines": list(lines),
    } | extra


def measures(root, part_number=1):
    return root.findall(f"part[{part_number}]/measure")


def pitched(measure, voice=None, staff=None):
    notes = [n for n in measure.findall("note") if n.find("pitch") is not None]
    if voice is not None:
        notes = [n for n in notes if n.findtext("voice") == str(voice)]
    if staff is not None:
        notes = [n for n in notes if n.findtext("staff") == str(staff)]
    return notes


def test_pickup_trims_virtual_rest_and_keeps_full_bar_grid_and_ties(tmp_path):
    data = score(
        [
            part(
                "Flute",
                73,
                [[168, 12, 65], [180, 24, 67], [204, 12, 69]],
            )
        ],
        tempo_marks=[[0, 90], [1, 100]],
        changes=[{"bar": 1, "fifths": 2, "mode": "major"}],
    )
    path = tmp_path / "pickup.musicxml"
    result = export(data, path)
    root = ET.parse(path).getroot()
    first, second = measures(root)

    assert result["snapped"] == 0
    assert first.attrib == {"number": "0", "implicit": "yes"}
    assert second.attrib == {"number": "1"}
    assert first.findtext("attributes/time/beats") == "4"
    assert first.findtext("attributes/time/beat-type") == "4"
    assert first.findtext("attributes/key/fifths") == "0"
    assert second.findtext("attributes/key/fifths") == "2"
    assert [int(n.findtext("duration")) for n in pitched(first)] == [12, 12]
    assert [int(n.findtext("duration")) for n in pitched(second)] == [12, 12]
    assert pitched(first)[1].find("tie").get("type") == "start"
    assert pitched(second)[0].find("tie").get("type") == "stop"
    assert [
        d.findtext("direction-type/metronome/per-minute")
        for d in root.findall(".//direction")
    ] == ["90.0", "100.0"]
    report = audit(path, data)
    assert report["exact_fraction"] == 1
    assert report["warnings"] == []
    assert report["errors"] == []
    rows = read_back(
        path,
        data,
        [
            {
                "part": "Flute",
                "pitch": 65,
                "quarter": 3.5,
                "duration": 0.25,
                "start": 12.0,
            }
        ],
    )
    assert rows[0]["quarter"] == 3.5
    assert not rows[0].get("false_positive")


def test_pickup_trims_both_keyboard_staves_and_empty_full_measure_rest(tmp_path):
    data = score(
        [
            part("Piano", 0, [[168, 24, 48]], [[168, 24, 72]]),
            part("Empty", 42),
        ]
    )
    path = tmp_path / "staff-rests.musicxml"
    export(data, path)
    root = ET.parse(path).getroot()
    piano_pickup, piano_full = measures(root, 1)
    assert piano_pickup.findtext("attributes/staves") == "2"
    assert len(pitched(piano_pickup, staff=1)) == 1
    assert len(pitched(piano_pickup, staff=2)) == 1
    assert [int(n.findtext("duration")) for n in pitched(piano_pickup)] == [24, 24]
    assert piano_full.find("backup/duration").text == "192"

    empty_pickup = measures(root, 2)[0]
    rest = empty_pickup.find("note/rest")
    assert rest is not None and rest.get("measure") == "yes"
    assert empty_pickup.findtext("note/duration") == "24"


def test_pickup_backups_use_pickup_length_for_two_voices(tmp_path):
    data = score(
        [
            part(
                "Clarinet",
                71,
                [[168, 24, 60], [192, 24, 62]],
                [[168, 24, 67], [192, 24, 69]],
            )
        ]
    )
    path = tmp_path / "voices.musicxml"
    export(data, path)
    first, second = measures(ET.parse(path).getroot())
    assert first.findtext("backup/duration") == "24"
    assert second.findtext("backup/duration") == "192"
    assert [len(pitched(first, voice=v)) for v in (1, 2)] == [1, 1]


@pytest.mark.parametrize("pickup", [0, -3, 192, 195, 25, True, 24.0, "24"])
def test_invalid_pickup_lengths_are_rejected(tmp_path, pickup):
    data = score([part("Flute", 73)], pickup_ticks=pickup)
    with pytest.raises(ValueError, match="pickup_ticks"):
        export(data, tmp_path / "invalid.musicxml")


def test_pickup_is_rejected_for_coarse_divisions(tmp_path):
    data = score([part("Flute", 73)], divisions=12)
    with pytest.raises(ValueError, match="divisions 48"):
        export(data, tmp_path / "coarse.musicxml")


def test_notes_before_pickup_are_rejected_without_snapping(tmp_path):
    data = score([part("Flute", 73, [[165, 3, 60], [168, 24, 62]])])
    with pytest.raises(ValueError, match="before pickup tick 168"):
        export(data, tmp_path / "early.musicxml")


@pytest.mark.parametrize("pickup", [3, 6, 24, 48, 96, 189])
def test_pickup_length_accepts_positions_on_the_three_tick_fine_grid(tmp_path, pickup):
    data = score([part("Flute", 73)], pickup_ticks=pickup)
    export(data, tmp_path / f"grid-{pickup}.musicxml")


def test_audit_infers_implicit_measure_length_without_score(tmp_path):
    data = score([part("Flute", 73, [[168, 24, 71]])])
    path = tmp_path / "inferred.musicxml"
    export(data, path)
    report = audit(path)
    assert report["attacks"] == 1
    assert report["warnings"] == []
    assert report["errors"] == []


def test_audit_and_read_back_use_displayed_unpitched_pitch(tmp_path):
    data = {
        **score([part("Percussion", 112, [[0, 24, 71]])]),
        "bars": 1,
        "pickup_ticks": None,
    }
    path = tmp_path / "unpitched.musicxml"
    export(data, path)
    root = ET.parse(path).getroot()
    note = root.find(".//note[pitch]")
    pitch = note.find("pitch")
    position = list(note).index(pitch)
    note.remove(pitch)
    displayed = ET.Element("unpitched")
    ET.SubElement(displayed, "display-step").text = "B"
    ET.SubElement(displayed, "display-octave").text = "4"
    note.insert(position, displayed)
    ET.ElementTree(root).write(path, encoding="utf-8", xml_declaration=True)

    report = audit(path, data)
    assert report["exact_fraction"] == 1
    assert report["errors"] == []
    rows = read_back(
        path,
        data,
        [
            {
                "part": "Percussion",
                "pitch": 71,
                "quarter": 0.0,
                "duration": 0.5,
                "start": 1.0,
            }
        ],
    )
    assert rows[0]["pitch"] == 71
    assert not rows[0].get("false_positive")

