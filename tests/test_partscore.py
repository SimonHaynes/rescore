import random
import xml.etree.ElementTree as ET
from collections import Counter

import pytest

from rescore.score.partscore import export


def part(lines, program=73, name="Flute", **extra):
    return dict(id=name, name=name, program=program, lines=lines, **extra)


def score(*parts, bars=2, beats=4, **extra):
    return dict(
        title="Test",
        bars=bars,
        beats=beats,
        beat_type=4,
        bpm=100,
        fifths=0,
        mode="major",
        changes=[],
        parts=list(parts),
    ) | extra


def sounding(path):
    """(onset, duration, midi) per part at concert pitch, with ties joined."""
    music21 = pytest.importorskip("music21")
    result = []
    staves = {}
    for stream in music21.converter.parse(path, forceSource=True).parts:
        stream = stream.toSoundingPitch()
        found = staves.setdefault(str(stream.id).split("-Staff")[0], [])
        for el in stream.recurse().notes:
            if not isinstance(el, (music21.note.Note, music21.chord.Chord)):
                continue
            onset = el.getOffsetInHierarchy(stream) * 12
            for n in el.notes if el.isChord else [el]:
                tie = n.tie or el.tie
                found.append(
                    (
                        onset,
                        el.duration.quarterLength * 12,
                        n.pitch.midi,
                        tie.type if tie else None,
                    )
                )
    for found in staves.values():
        notes, held = Counter(), {}
        for onset, duration, pitch, tie in sorted(found, key=lambda x: x[0]):
            begin = held.pop((pitch, onset), onset)
            if tie in ("start", "continue"):
                held[pitch, onset + duration] = begin
            else:
                notes[int(begin), int(onset + duration - begin), pitch] += 1
        assert not held
        result.append(notes)
    return result


def expected(p):
    return Counter(tuple(n) for line in p["lines"] for n in line)


def check_bars(path):
    for p in ET.parse(path).getroot().findall("part"):
        staves = None
        for measure in p.findall("measure"):
            beats = measure.findtext("attributes/time/beats") or staves
            staves = beats
            totals = Counter()
            for note in measure.findall("note"):
                if note.find("chord") is None:
                    totals[note.findtext("voice")] += int(note.findtext("duration"))
            assert set(totals.values()) == {int(beats) * 12}
            for voice in totals:
                open_ = False
                for note in measure.findall("note"):
                    if note.findtext("voice") != voice:
                        continue
                    for t in note.findall("notations/tuplet"):
                        assert open_ == (t.get("type") == "stop")
                        open_ = t.get("type") == "start"
                assert not open_


def roundtrip(tmp_path, data):
    path = tmp_path / "out.musicxml"
    result = export(data, path)
    assert result["snapped"] == 0
    check_bars(path)
    assert sounding(path) == [expected(p) for p in data["parts"]]
    return ET.parse(path).getroot()


@pytest.mark.parametrize("program", [71, 60, 56, 64, 65, 66, 67, 69, 43, 27, 33])
@pytest.mark.parametrize("fifths", [-5, 0, 5])
def test_transposing(tmp_path, program, fifths):
    line = [[i * 12, 12, 48 + i * 3] for i in range(8)]
    root = roundtrip(tmp_path, score(part([line], program), fifths=fifths))
    assert -6 <= int(root.findtext(".//key/fifths")) <= 6
    assert root.find(".//transpose") is not None


def test_voices_ties_chords_and_key_change(tmp_path):
    lines = [
        [[0, 30, 72], [30, 30, 74], [60, 36, 76]],
        [[6, 48, 60], [6, 48, 64], [54, 3, 62]],
    ]
    data = score(part(lines), changes=[{"bar": 2, "fifths": -3, "mode": "minor"}])
    root = roundtrip(tmp_path, data)
    assert {v.text for v in root.iter("voice")} == {"1", "2"}


@pytest.mark.parametrize(
    "line,kind",
    [
        ([[0, 4, 60], [8, 4, 62], [12, 8, 64], [20, 4, 65]], "eighth"),
        ([[0, 8, 60], [16, 8, 62], [24, 16, 64], [40, 8, 65]], "quarter"),
        ([[0, 2, 60], [4, 2, 62], [6, 4, 64], [10, 2, 65]], "16th"),
    ],
)
def test_triplets(tmp_path, line, kind):
    root = roundtrip(tmp_path, score(part([line])))
    assert {x.text for x in root.iter("normal-type")} == {kind}
    assert any(n.find("rest") is not None and n.find("time-modification") is not None
               for n in root.iter("note"))


def test_three_four(tmp_path):
    roundtrip(tmp_path, score(part([[[0, 36, 60], [36, 18, 62], [54, 18, 64]]]), beats=3))


def test_piano_and_names(tmp_path):
    piano = part([[[0, 24, 76], [24, 48, 79]], [[0, 72, 40], [0, 72, 47]]], 0, "Piano")
    data = score(piano)
    root = roundtrip(tmp_path, data)
    assert root.findtext(".//staves") == "2"
    assert [c.findtext("sign") for c in root.iter("clef")] == ["G", "F"]
    many = [part([[[0, 12, 60]]], 40, "Violin") for _ in range(17)]
    export(score(*many), tmp_path / "many.musicxml")
    root = ET.parse(tmp_path / "many.musicxml").getroot()
    assert [x.text for x in root.iter("part-name")][:2] == ["Violin 1", "Violin 2"]
    channels = [int(x.text) for x in root.iter("midi-channel")]
    assert 10 not in channels and max(channels) == 16 and channels[15] == 1


def test_uncertain_and_remark(tmp_path):
    data = score(
        part([[[0, 12, 60], [36, 24, 62]]], uncertain=[[0, 1]], remark="check")
    )
    root = roundtrip(tmp_path, data)
    heads = [
        n.findtext("pitch/step")
        for n in root.iter("note")
        if n.find("notehead[@parentheses='yes']") is not None
    ]
    assert heads == ["D", "D"]  # both halves of the tied note
    assert root.findtext(".//words") == "check"


def test_snapping_and_errors(tmp_path):
    path = tmp_path / "out.musicxml"
    crowded = [[0, 1, 60], [1, 1, 61], [2, 1, 62], [3, 8, 63], [95, 1, 64]]
    assert export(score(part([crowded])), path)["snapped"] > 0
    check_bars(path)
    for line in ([[0, 12, 60], [6, 12, 62]], [[0, 0, 60]], [[90, 12, 60]]):
        with pytest.raises(ValueError):
            export(score(part([line])), path)


def test_random_bar_totals(tmp_path):
    rng = random.Random(1)
    path = tmp_path / "out.musicxml"
    for case in range(200):
        bars, beats = rng.randint(1, 4), rng.choice((2, 3, 4, 5))
        lines = []
        for _ in range(rng.randint(1, 4)):
            step = rng.choice((1, 2, 3, 4))
            line, t = [], 0
            while True:
                t += rng.choice((0, 0, step, 12))
                d = step * rng.randint(1, 12)
                if t + d > bars * beats * 12:
                    break
                line.append([t, d, rng.randint(36, 90)])
                t += d
            lines.append(line)
        program = rng.choice((0, 41, 67, 73))
        export(score(part(lines, program), bars=bars, beats=beats), path)
        check_bars(path)
