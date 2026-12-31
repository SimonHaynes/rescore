import xml.etree.ElementTree as ET

from rescore.score.partscore import export


def score(parts, *, bars=2, **extra):
    return {
        "title": "Inactive voices",
        "bars": bars,
        "beats": 4,
        "beat_type": 4,
        "divisions": 48,
        "bpm": 96,
        "fifths": 0,
        "mode": "major",
        "changes": [],
        "parts": parts,
    } | extra


def part(name, program, *lines):
    return {"id": name, "name": name, "program": program, "lines": list(lines)}


def write(tmp_path, data):
    path = tmp_path / "rests.musicxml"
    export(data, path)
    return ET.parse(path).getroot()


def measure(root, part_number=1, number=1):
    return root.findall(f"part[{part_number}]/measure")[number - 1]


def voice_notes(measure_node, voice, staff=None):
    notes = [n for n in measure_node.findall("note") if n.findtext("voice") == str(voice)]
    if staff is not None:
        notes = [n for n in notes if n.findtext("staff") == str(staff)]
    return notes


def rests(measure_node, voice, staff=None):
    return [n for n in voice_notes(measure_node, voice, staff) if n.find("rest") is not None]


def hidden(nodes):
    return bool(nodes) and all(n.get("print-object") == "no" for n in nodes)


def written_pitches(root):
    pitches = []
    for note in root.findall(".//note"):
        pitch = note.find("pitch")
        if pitch is not None:
            pitches.append(
                (
                    pitch.findtext("step"),
                    int(pitch.findtext("alter", "0")),
                    int(pitch.findtext("octave")),
                )
            )
    return pitches


def test_silent_primary_rest_is_hidden_while_secondary_voice_holds_note(tmp_path):
    root = write(
        tmp_path,
        score(
            [
                part(
                    "Flute",
                    73,
                    [[0, 48, 72]],
                    [[0, 240, 60]],
                )
            ]
        ),
    )
    second = measure(root, number=2)
    primary_rest = rests(second, 1)
    held_secondary = [n for n in voice_notes(second, 2) if n.find("pitch") is not None]
    assert len(primary_rest) == 1
    assert hidden(primary_rest)
    assert len(held_secondary) == 1
    assert held_secondary[0].findtext("duration") == "48"
    assert written_pitches(root) == [
        ("C", 0, 5),
        ("C", 0, 4),
        ("C", 0, 4),
    ]
    assert second.findtext("backup/duration") == "192"


def test_silent_extra_voices_in_pickup_hide_only_after_primary_voice(tmp_path):
    root = write(
        tmp_path,
        score(
            [
                part(
                    "Flute",
                    73,
                    [[192, 48, 72]],
                    [[192, 48, 67]],
                    [[192, 48, 64]],
                )
            ],
            pickup_ticks=24,
        ),
    )
    pickup = root.find("part/measure")
    assert pickup.attrib == {"number": "0", "implicit": "yes"}
    for voice in (1, 2, 3):
        voice_rest = rests(pickup, voice)
        assert len(voice_rest) == 1
        assert int(voice_rest[0].findtext("duration")) == 24
        assert (voice_rest[0].get("print-object") == "no") is (voice != 1)
    assert rests(pickup, 1)[0].find("rest").get("measure") == "yes"


def test_fully_silent_bar_displays_only_first_voice_rest(tmp_path):
    root = write(
        tmp_path,
        score(
            [
                part(
                    "Flute",
                    73,
                    [[0, 48, 72]],
                    [[0, 48, 67]],
                    [[0, 48, 64]],
                )
            ]
        ),
    )
    second = measure(root, number=2)
    for voice in (1, 2, 3):
        voice_rest = rests(second, voice)
        assert len(voice_rest) == 1
        assert (voice_rest[0].get("print-object") == "no") is (voice != 1)
        assert voice_rest[0].find("rest").get("measure") == "yes"
    assert int(second.findtext("note/duration")) == 192


def test_piano_rest_visibility_is_independent_for_each_staff(tmp_path):
    root = write(
        tmp_path,
        score(
            [
                part(
                    "Piano",
                    0,
                    [[0, 48, 72]],
                    [[0, 240, 76]],
                    [[0, 48, 48]],
                    [[0, 48, 40]],
                )
            ]
        ),
    )
    second = measure(root, number=2)
    upper_primary_rest = rests(second, 1, staff=1)
    upper_secondary_note = [
        n for n in voice_notes(second, 2, staff=1) if n.find("pitch") is not None
    ]
    lower_rests = rests(second, 5, staff=2) + rests(second, 6, staff=2)
    assert len(upper_primary_rest) == 1 and hidden(upper_primary_rest)
    assert len(upper_secondary_note) == 1
    assert len(lower_rests) == 2
    assert lower_rests[0].get("print-object") is None
    assert hidden(lower_rests[1:])
    assert second.findtext("backup/duration") == "192"


def test_rests_inside_partially_sounding_voices_stay_visible_and_pitches_unchanged(
    tmp_path,
):
    root = write(
        tmp_path,
        score(
            [
                part(
                    "Clarinet",
                    71,
                    [[0, 48, 60], [96, 48, 64]],
                    [[0, 24, 67], [144, 24, 69]],
                )
            ]
        ),
    )
    first = measure(root, number=1)
    primary_notes = voice_notes(first, 1)
    primary_rests = rests(first, 1)
    assert [n.findtext("pitch/step") for n in primary_notes] == [
        "D",
        None,
        "F",
        None,
    ]
    assert len(primary_rests) == 2
    assert all(n.get("print-object") is None for n in primary_rests)
    assert written_pitches(root) == [
        ("D", 0, 4),
        ("F", 1, 4),
        ("A", 0, 4),
        ("B", 0, 4),
    ]
