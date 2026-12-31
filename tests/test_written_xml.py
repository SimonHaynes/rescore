import xml.etree.ElementTree as ET

from rescore.score.partscore import export
from benchmarks.written_xml import audit, read_back


def _score(parts, **extra):
    return {
        "title": "Audit",
        "bars": 1,
        "beats": 4,
        "beat_type": 4,
        "bpm": 96,
        "fifths": 0,
        "mode": "major",
        "changes": [],
        "parts": parts,
    } | extra


def test_transposition_ties_and_tempo_counts(tmp_path):
    # Trumpet is written a major second above concert pitch. The 60 tick note
    # crosses the barline and is emitted as two tied XML notes.
    score = _score(
        [
            {
                "id": "t",
                "name": "Trumpet",
                "program": 56,
                "lines": [[[0, 60, 60], [60, 36, 64]]],
            }
        ],
        bars=2,
    )
    path = tmp_path / "score.musicxml"
    export(score, path)
    report = audit(path, score)
    assert report["printed_tempo_marks"] == 1
    assert report["playback_tempo_events"] == 1
    assert report["ties"] >= 2
    assert report["attacks"] == 2
    assert report["exact_retained"] == 2
    assert report["exact_fraction"] == 1
    assert not report["errors"]


def test_unprinted_playback_tempo_and_voice_bars(tmp_path):
    score = _score(
        [
            {
                "id": "p",
                "name": "Piano",
                "program": 0,
                "lines": [[[0, 12, 60], [24, 24, 64]]],
            }
        ],
        beat_durations=[0.5, 0.6, 0.5, 0.5],
    )
    path = tmp_path / "score.musicxml"
    export(score, path)
    root = ET.parse(path).getroot()
    # beat tempo events are playback directives; only the initial metronome is printed.
    assert len(root.findall(".//direction-type/metronome")) == 1
    report = audit(path, score)
    assert report["printed_tempo_marks"] == 1
    assert report["playback_tempo_events"] == 5
    assert report["warnings"] == []


def test_audit_reports_bad_bar_capacity(tmp_path):
    score = _score(
        [{"id": "f", "name": "Flute", "program": 73, "lines": [[[0, 12, 60]]]}]
    )
    path = tmp_path / "score.musicxml"
    export(score, path)
    root = ET.parse(path).getroot()
    note = root.find(".//part/measure/note")
    # Change a duration while retaining well-formed XML: the voice no longer fills its bar.
    note.find("duration").text = "6"
    ET.ElementTree(root).write(path, encoding="utf-8", xml_declaration=True)
    report = audit(path, score)
    assert any(
        "has " in warning and "/48 ticks" in warning for warning in report["warnings"]
    )


def test_chords_tuplets_and_voice_backups(tmp_path):
    score = _score(
        [
            {
                "id": "p",
                "name": "Piano",
                "program": 0,
                "lines": [
                    [[0, 4, 60], [0, 4, 64], [8, 4, 67], [12, 8, 69], [24, 24, 71]],
                    [[0, 48, 40]],
                ],
            }
        ]
    )
    path = tmp_path / "score.musicxml"
    export(score, path)
    report = audit(path, score)
    assert report["chord_tones"] == 1
    assert report["tuplet_notes"] > 0
    assert report["exact_fraction"] == 1
    assert report["errors"] == []
    assert report["warnings"] == []


def test_three_four_meter_is_inherited_across_measures(tmp_path):
    score = _score(
        [
            {
                "id": "f",
                "name": "Flute",
                "program": 73,
                "lines": [[[0, 36, 60], [36, 36, 62]]],
            }
        ],
        bars=2,
        beats=3,
    )
    path = tmp_path / "score.musicxml"
    export(score, path)
    report = audit(path, score)
    assert report["warnings"] == []
    assert report["exact_retained"] == report["exact_expected"] == 2


def test_retention_includes_an_omitted_xml_part_and_empty_score_part(tmp_path):
    score = _score(
        [
            {"id": "f", "name": "Flute", "program": 73, "lines": [[[0, 12, 60]]]},
            {"id": "o", "name": "Oboe", "program": 68, "lines": [[[0, 12, 67]]]},
            {"id": "e", "name": "Empty", "program": 73, "lines": [[]]},
        ]
    )
    path = tmp_path / "score.musicxml"
    export(score, path)
    root = ET.parse(path).getroot()
    root.remove(root.findall("part")[1])
    ET.ElementTree(root).write(path, encoding="utf-8", xml_declaration=True)
    report = audit(path, score)
    assert len(report["retention"]) == 3
    assert report["retention"][1]["present"] is False
    assert report["retention"][1]["expected"] == 1
    assert report["retention"][1]["retained"] == 0
    assert report["retention"][2]["expected"] == 0
    assert report["exact_expected"] == 2
    assert report["exact_retained"] == 1


def test_read_back_preserves_source_seconds_and_reads_actual_xml_values(tmp_path):
    score = _score(
        [
            {
                "id": "f",
                "name": "Flute",
                "program": 73,
                "lines": [[[0, 12, 60], [12, 12, 62]]],
            }
        ]
    )
    path = tmp_path / "read-back.musicxml"
    export(score, path)
    events = [
        {
            "part": "f",
            "instrument": "flute",
            "pitch": 60,
            "start": 0.2,
            "quarter": 0.0,
            "duration": 1.0,
        },
        {
            "part": "f",
            "instrument": "flute",
            "pitch": 62,
            "start": 0.7,
            "quarter": 1.0,
            "duration": 1.0,
        },
    ]
    root = ET.parse(path).getroot()
    notes = [n for n in root.findall(".//note") if n.find("pitch") is not None]
    notes[0].find("duration").text = "15"
    notes[1].find("duration").text = "6"
    ET.ElementTree(root).write(path, encoding="utf-8", xml_declaration=True)

    result = read_back(path, score, events)
    assert len(result) == 2
    assert [event["start"] for event in result] == [0.2, 0.7]
    assert [event["quarter"] for event in result] == [0.0, 1.25]
    assert [event["duration"] for event in result] == [1.25, 0.5]
    assert [event["instrument"] for event in result] == ["flute", "flute"]


def test_read_back_uses_forty_eight_divisions_without_rounding(tmp_path):
    score = _score(
        [
            {
                "id": "f",
                "name": "Flute",
                "program": 73,
                "lines": [[[0, 3, 60], [3, 6, 62], [9, 9, 64]]],
            }
        ],
        divisions=48,
    )
    path = tmp_path / "fine-read-back.musicxml"
    export(score, path)
    events = [
        {
            "part": "f",
            "instrument": "flute",
            "pitch": pitch,
            "start": start,
            "quarter": onset / 48,
            "duration": duration / 48,
        }
        for pitch, start, onset, duration in (
            (60, 0.1, 0, 3),
            (62, 0.2, 3, 6),
            (64, 0.3, 9, 9),
        )
    ]
    result = read_back(path, score, events)
    assert [event["pitch"] for event in result] == [60, 62, 64]
    assert [event["start"] for event in result] == [0.1, 0.2, 0.3]
    assert [event["quarter"] for event in result] == [0.0, 3 / 48, 9 / 48]
    assert [event["duration"] for event in result] == [3 / 48, 6 / 48, 9 / 48]


def test_read_back_drops_removed_attacks_and_keeps_insertions_as_false_positives(
    tmp_path,
):
    score = _score(
        [
            {
                "id": "f",
                "name": "Flute",
                "program": 73,
                "lines": [[[0, 12, 60], [12, 12, 62], [24, 12, 64]]],
            }
        ]
    )
    path = tmp_path / "edited.musicxml"
    export(score, path)
    events = [
        {
            "part": "f",
            "instrument": "flute",
            "pitch": pitch,
            "start": i + 0.25,
            "quarter": float(i),
            "duration": 1.0,
        }
        for i, pitch in enumerate((60, 62, 64))
    ]
    root = ET.parse(path).getroot()
    notes = root.findall(".//note")
    removed = next(n for n in notes if n.findtext("pitch/step") == "D")
    position = list(removed).index(removed.find("pitch"))
    removed.remove(removed.find("pitch"))
    removed.insert(position, ET.Element("rest"))
    inserted = [n for n in notes if n.find("rest") is not None][-1]
    inserted.remove(inserted.find("rest"))
    pitch = ET.Element("pitch")
    ET.SubElement(pitch, "step").text = "F"
    ET.SubElement(pitch, "octave").text = "4"
    inserted.insert(0, pitch)
    ET.ElementTree(root).write(path, encoding="utf-8", xml_declaration=True)

    result = read_back(path, score, events)
    assert len(result) == 3
    assert [event["pitch"] for event in result] == [60, 64, 65]
    assert result[0]["start"] == 0.25
    assert result[1]["start"] == 2.25
    assert result[2]["start"] < -100
    assert result[2]["false_positive"] is True
    assert (result[2]["part"], result[2]["instrument"]) == ("f", "Flute")
    assert (result[2]["quarter"], result[2]["duration"]) == (3.0, 1.0)


def test_read_back_matches_transposed_ties_and_unison_duplicates_once(tmp_path):
    score = _score(
        [
            {
                "id": "t",
                "name": "Trumpet",
                "program": 56,
                "lines": [[[0, 60, 60], [0, 60, 60], [60, 36, 60]]],
            }
        ],
        bars=2,
    )
    path = tmp_path / "duplicate-ties.musicxml"
    export(score, path)
    events = [
        {
            "part": "t",
            "instrument": "trumpet",
            "pitch": 60,
            "start": start,
            "quarter": quarter,
            "duration": duration,
        }
        for start, quarter, duration in (
            (1.1, 0.0, 5.0),
            (1.2, 0.0, 5.0),
            (2.1, 5.0, 3.0),
        )
    ]
    result = read_back(path, score, events)
    assert len(result) == 3
    assert [event["pitch"] for event in result] == [60, 60, 60]
    assert [event["start"] for event in result] == [1.1, 1.2, 2.1]
    assert [event["quarter"] for event in result] == [0.0, 0.0, 5.0]
    assert [event["duration"] for event in result] == [5.0, 5.0, 3.0]


def test_read_back_never_matches_one_source_twice(tmp_path):
    score = _score(
        [{"id": "f", "name": "Flute", "program": 73, "lines": [[[0, 12, 60]]]}]
    )
    path = tmp_path / "duplicated-xml-attack.musicxml"
    export(score, path)
    root = ET.parse(path).getroot()
    measure = root.find("part/measure")
    original = next(n for n in measure.findall("note") if n.find("pitch") is not None)
    duplicate = ET.fromstring(ET.tostring(original))
    duplicate.insert(0, ET.Element("chord"))
    measure.insert(list(measure).index(original) + 1, duplicate)
    ET.ElementTree(root).write(path, encoding="utf-8", xml_declaration=True)
    event = {
        "part": "f",
        "instrument": "flute",
        "pitch": 60,
        "start": 0.4,
        "quarter": 0.0,
        "duration": 1.0,
    }

    result = read_back(path, score, [event])
    assert len(result) == 2
    assert result[0]["start"] == 0.4
    assert result[1]["start"] < -100
    assert result[1]["false_positive"] is True


def test_read_back_does_not_match_distant_same_pitch_event(tmp_path):
    score = _score(
        [{"id": "f", "name": "Flute", "program": 73, "lines": [[[0, 12, 60]]]}]
    )
    path = tmp_path / "distant.musicxml"
    export(score, path)
    event = {
        "part": "f",
        "instrument": "flute",
        "pitch": 60,
        "start": 8.0,
        "quarter": 8.0,
        "duration": 1.0,
    }
    result = read_back(path, score, [event])
    assert len(result) == 1
    assert result[0]["start"] < -100
    assert result[0]["quarter"] == 0
    assert result[0]["duration"] == 1
