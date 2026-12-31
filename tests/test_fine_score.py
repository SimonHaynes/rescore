import xml.etree.ElementTree as ET

import pytest

from rescore.score.partscore import export
from benchmarks.written_xml import audit


def score(parts, *, bars=1, beats=4, beat_type=4, **extra):
    return {
        "title": "Fine grid",
        "bars": bars,
        "beats": beats,
        "beat_type": beat_type,
        "divisions": 48,
        "bpm": 96,
        "fifths": 0,
        "mode": "major",
        "changes": [],
        "parts": parts,
    } | extra


def part(name, program, lines):
    return {"id": name, "name": name, "program": program, "lines": lines}


def test_straight_64th_32nd_and_dotted_values_are_exact(tmp_path):
    data = score(
        [part("Flute", 73, [[[0, 3, 60], [3, 6, 62], [9, 9, 64], [18, 18, 65]]])]
    )
    path = tmp_path / "fine.musicxml"
    result = export(data, path)
    report = audit(path, data)
    assert result["snapped"] == 0
    assert report["divisions"] == 48
    assert report["exact_fraction"] == 1
    assert audit(path)["divisions"] == 48
    root = ET.parse(path).getroot()
    assert root.findtext(".//attributes/divisions") == "48"
    assert {
        n.findtext("type")
        for n in root.findall(".//note")
        if n.find("pitch") is not None
    } >= {"64th", "32nd"}
    assert any(n.find("dot") is not None for n in root.findall(".//note"))


def test_precise_mode_counts_values_snapped_off_the_three_tick_grid(tmp_path):
    data = score([part("Flute", 73, [[[1, 3, 60]]])])
    result = export(data, tmp_path / "snapped.musicxml")
    assert result["snapped"] == 1


@pytest.mark.parametrize("beats", [3, 6])
def test_compound_eighth_meters_remain_ordinary_and_beam_in_threes(tmp_path, beats):
    bars = 2 if beats == 3 else 1
    line = [[i * 24, 24, 60 + i % 5] for i in range(beats * bars)]
    data = score([part("Flute", 73, [line])], bars=bars, beats=beats, beat_type=8)
    path = tmp_path / f"{beats}-8.musicxml"
    export(data, path)
    report = audit(path, data)
    assert report["exact_fraction"] == 1
    assert report["warnings"] == []
    assert not list(ET.parse(path).getroot().iter("time-modification"))
    assert ET.parse(path).getroot().findtext(".//time/beat-type") == "8"
    measures = ET.parse(path).getroot().findall("part/measure")
    for measure in measures:
        beamed = [n for n in measure.findall("note") if n.find("pitch") is not None]
        assert [n.find("beam").text for n in beamed[:3]] == [
            "begin",
            "continue",
            "end",
        ]


def test_triplet_grid_restarts_at_odd_sized_3_8_bars(tmp_path):
    line = [
        [0, 24, 60],
        [24, 24, 62],
        [48, 24, 64],
        [72, 16, 65],
        [88, 16, 67],
        [104, 16, 69],
        [120, 24, 71],
    ]
    data = score([part("Flute", 73, [line])], bars=2, beats=3, beat_type=8)
    path = tmp_path / "odd-bar-triplet.musicxml"
    export(data, path)
    root = ET.parse(path).getroot()
    report = audit(path, data)
    assert report["exact_fraction"] == 1
    assert {
        n.findtext("normal-type") for n in root.findall(".//time-modification")
    } == {"eighth"}
    notes = [
        n for n in root.findall("part/measure[2]/note") if n.find("pitch") is not None
    ]
    assert [n.find("beam").text for n in notes[:3]] == ["begin", "continue", "end"]
    assert notes[3].find("beam") is None


@pytest.mark.parametrize(
    "line,normal_type",
    [
        ([[0, 32, 60], [32, 32, 62], [64, 32, 64], [96, 96, 67]], "quarter"),
        ([[0, 16, 60], [16, 16, 62], [32, 16, 64], [48, 144, 67]], "eighth"),
        ([[0, 8, 60], [8, 8, 62], [16, 8, 64], [24, 168, 67]], "16th"),
    ],
)
def test_triplet_scales(line, normal_type, tmp_path):
    data = score([part("Oboe", 68, [line])])
    path = tmp_path / f"triplet-{normal_type}.musicxml"
    export(data, path)
    root = ET.parse(path).getroot()
    report = audit(path, data)
    assert report["exact_fraction"] == 1
    assert report["warnings"] == []
    assert {
        n.findtext("normal-type") for n in root.findall(".//time-modification")
    } == {normal_type}


def test_quarter_triplet_can_start_on_the_second_quarter(tmp_path):
    line = [[0, 48, 57], [48, 32, 60], [80, 32, 62], [112, 32, 64], [144, 48, 67]]
    path = tmp_path / "shifted-quarter-triplet.musicxml"
    data = score([part("Oboe", 68, [line])])
    export(data, path)
    root = ET.parse(path).getroot()
    report = audit(path, data)
    assert report["exact_fraction"] == 1
    assert {
        n.findtext("normal-type") for n in root.findall(".//time-modification")
    } == {"quarter"}


def test_dotted_eighth_on_beat_two_keeps_one_written_value(tmp_path):
    line = [[0, 48, 60], [48, 36, 62], [84, 108, 64]]
    path = tmp_path / "dotted-on-beat-two.musicxml"
    data = score([part("Oboe", 68, [line])])
    export(data, path)
    root = ET.parse(path).getroot()
    note = next(n for n in root.findall(".//note") if n.findtext("pitch/step") == "D")
    assert note.findtext("duration") == "36"
    assert note.findtext("type") == "eighth"
    assert note.find("dot") is not None
    assert audit(path, data)["exact_fraction"] == 1


def test_64th_immediately_after_triplet_remains_binary(tmp_path):
    line = [[0, 16, 60], [16, 16, 62], [32, 16, 64], [48, 3, 65], [51, 141, 67]]
    path = tmp_path / "triplet-next-to-64th.musicxml"
    data = score([part("Oboe", 68, [line])])
    export(data, path)
    root = ET.parse(path).getroot()
    assert {
        n.findtext("normal-type") for n in root.findall(".//time-modification")
    } == {"eighth"}
    notes = [n for n in root.findall(".//note") if n.findtext("pitch/step") == "F"]
    assert any(
        n.findtext("duration") == "3" and n.findtext("type") == "64th" for n in notes
    )
    assert audit(path, data)["exact_fraction"] == 1


def test_64th_run_has_all_four_beams(tmp_path):
    data = score([part("Flute", 73, [[[i * 3, 3, i + 60] for i in range(8)]])])
    path = tmp_path / "beamed.musicxml"
    export(data, path)
    run = ET.parse(path).findall(".//note[pitch]")
    assert len(run) == 8
    assert [b.text for b in run[0].findall("beam")] == ["begin"] * 4
    assert [b.text for b in run[-1].findall("beam")] == ["end"] * 4
    assert audit(path, data)["exact_fraction"] == 1


def test_unison_chord_is_deterministic_and_retained(tmp_path):
    data = score([part("Flute", 73, [[[0, 48, 60], [0, 48, 60], [48, 144, 60]]])])
    first, second = tmp_path / "unison-a.musicxml", tmp_path / "unison-b.musicxml"
    export(data, first)
    export(data, second)
    assert first.read_bytes() == second.read_bytes()
    root = ET.parse(first).getroot()
    assert len(root.findall(".//chord")) == 1
    report = audit(first, data)
    assert report["attacks"] == 3
    assert report["exact_fraction"] == 1


def test_ties_mixed_rhythms_sparse_tempi_and_multiple_parts(tmp_path):
    data = score(
        [
            part(
                "Clarinet",
                71,
                [[[0, 201, 60], [201, 12, 62], [213, 9, 64], [222, 24, 65]]],
            ),
            part("Cello", 42, [[[0, 48, 48], [48, 48, 50], [96, 96, 52]]]),
        ],
        bars=2,
        tempo_marks=[[1, 108]],
        beat_durations=[0.5] * 8,
    )
    path = tmp_path / "ensemble.musicxml"
    export(data, path)
    root = ET.parse(path).getroot()
    report = audit(path, data)
    assert report["parts"] == 2
    assert report["ties"] > 0
    assert report["exact_fraction"] == 1
    assert report["printed_tempo_marks"] == 2
    assert report["playback_tempo_events"] == 2
    assert len(root.findall("part[2]//direction")) == 0


def test_precise_mode_accepts_half_note_denominator(tmp_path):
    data = score(
        [part("Flute", 73, [[[0, 96, 60], [96, 96, 62]]])], beats=2, beat_type=2
    )
    path = tmp_path / "two-four-halftime.musicxml"
    export(data, path)
    assert audit(path, data)["exact_fraction"] == 1
    assert ET.parse(path).getroot().findtext(".//time/beat-type") == "2"


@pytest.mark.parametrize(
    "changes", [{"divisions": 24}, {"divisions": 48.0}, {"beat_type": 3}]
)
def test_precise_mode_rejects_unsupported_grids(tmp_path, changes):
    data = score([part("Flute", 73, [[]])]) | changes
    with pytest.raises(ValueError):
        export(data, tmp_path / "invalid.musicxml")


def test_precise_musicxml_validates_against_cached_xsd(tmp_path):
    etree = pytest.importorskip("lxml.etree")
    from pathlib import Path

    folder = Path.home() / ".cache/rescore/musicxml-4"
    if not (folder / "musicxml.xsd").is_file():
        pytest.skip("Optional local MusicXML 4.0 schema is unavailable")
    schema_root = etree.fromstring(
        (folder / "musicxml.xsd")
        .read_bytes()
        .replace(b"http://www.musicxml.org/xsd/", (folder.as_uri() + "/").encode())
    )
    schema = etree.XMLSchema(schema_root)
    data = score(
        [part("Trumpet", 56, [[[0, 32, 60], [32, 32, 62], [64, 32, 64], [96, 96, 67]]])]
    )
    path = tmp_path / "schema.musicxml"
    export(data, path)
    schema.assertValid(etree.parse(str(path)))


@pytest.mark.parametrize("onset,end,expected", [
    (72,192,[24,96]), (48,192,[144]), (24,120,[24,48,24]),
    (24,168,[24,96,24]), (48,84,[36]), (0,192,[192]),
])
def test_aligned_sustains_avoid_artificial_32nds_and_64ths(onset, end, expected):
    from rescore.score.partscore import _fine_split
    assert [n for _,n,_,_ in _fine_split(onset,end)] == expected


def test_compound_meter_uses_dotted_beats_for_rests_and_attacks():
    from rescore.score.partscore import _fine_split
    for rest in (True,False):
        assert [n for _,n,_,_ in _fine_split(72,144,rest=rest,group=72)] == [72]


def test_all_binary_intervals_tile_and_preserve_their_coarsest_subdivision():
    from rescore.score.partscore import _fine_split
    for step in (3,6,12,24,48):
        for start in range(0,192,step):
            for end in range(start+step,193,step):
                pieces = list(_fine_split(start,end))
                assert pieces[0][0] == start
                assert sum(n for _,n,_,_ in pieces) == end-start
                assert all(n % step == 0 for _,n,_,_ in pieces)
