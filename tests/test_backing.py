import xml.etree.ElementTree as ET

import pytest

from rescore.arranger.templates import arrange, plan
from rescore.arranger.backing import keyboard, material, pulse_ticks
from rescore.arranger.instruments import PARTS
from rescore.arranger.musicxml import export
from rescore.arranger.review import review


def sheet(meter=4):
    return {
        "title": "Parts",
        "meter": meter,
        "bpm": 120,
        "fifths": 0,
        "mode": "major",
        "beats": [0.5 * i for i in range(6 * meter + 1)],
        "bars": [
            {
                "energy": 0.6,
                "melody": [[0, meter * 4, 79]],
                "chords": [[0, 0, "maj", 0]],
                "texture": {"density": 4, "level": 0.6, "accents": [0.9] * (4 * meter)},
            }
            for _ in range(6)
        ],
    }


def test_hold_rests_and_harmonic_fallback():
    data = sheet()
    data["bars"][3]["bass"] = [[12, 8, 40]]
    data["bars"][3]["response"] = [[6, 4, 60]]
    layout = plan(data, "orchestra")
    score = arrange(data, layout)
    assert not review(score)["errors"]
    assert all(s["roles"]["va"] == "inner" for s in layout["sections"])
    bass = score["parts"]["cb"]["notes"]
    assert [(t, d, p % 12) for t, d, p in bass if 48 <= t < 80] == [(60, 8, 4)]
    assert any(t == 80 and p % 12 == 0 for t, d, p in bass)
    assert [
        (t, d, p % 12) for t, d, p in score["parts"]["va"]["notes"] if 48 <= t < 64
    ] == [(54, 4, 0)]
    assert [t for t, d, p in score["parts"]["v1"]["notes"]] == list(range(0, 96, 16))


def test_filter_leakage_and_keep_supported_passing_tone():
    data = sheet()
    data["bars"][0].update(
        response=[[0, 4, 67], [4, 2, 62], [6, 4, 64], [10, 6, 61]],
        response_support=[1, 0.81, 0.1, 0.95],
    )
    assert material(data, "response", 1) == [(4, 2, 62)]


def test_keyboard_preserves_bass_during_inner_entry():
    notes = keyboard(
        [[0, 16, 48]], [(2, 4, 64), (8, 8, 59)], PARTS["lh"], "advanced", 16, []
    )
    assert notes == [[0, 2, 48], [2, 4, 48], [2, 4, 52], [6, 10, 48]]


def test_waltz_accents_do_not_overlap_and_binary_meter_keeps_offbeats():
    data = sheet(3)
    assert pulse_ticks(data["bars"][0], 3, 1) == [4, 8]
    score = arrange(data, plan(data))
    assert not review(score)["errors"]
    data = sheet()
    accents = data["bars"][0]["texture"]["accents"] = [0] * 16
    accents[2] = accents[10] = 1
    assert pulse_ticks(data["bars"][0], 4, 1) == [2, 10]


def test_tempo_map_is_bounded_and_respects_ability(tmp_path):
    data = sheet()
    data["beats"][1] = 0.2
    score = arrange(data, plan(data))
    assert score["beat_durations"][:2] == pytest.approx([0.35, 0.675])
    path = tmp_path / "map.musicxml"
    export(score, path)
    tempo = ET.parse(path).findall("part/measure/sound[@tempo]")
    assert len(tempo) == 24
    assert tempo[1].findtext("offset") == "4"
    assert float(tempo[1].get("tempo")) == pytest.approx(60 / 0.675, abs=0.001)
    assert not arrange(data, plan(data, ability="beginner"))["beat_durations"]


def test_review_uses_performed_seconds_for_breaths():
    data = sheet()
    score = arrange(data, plan(data))
    score["parts"]["fl"]["notes"] = [[0, 80, 79]]
    score["beat_durations"] = [0.6] * 24
    report = review(score)
    assert report["parts"]["fl"]["longest_run_seconds"] == 12
    assert any("fl plays" in w for w in report["warnings"])
    score["beat_durations"].pop()
    assert review(score)["errors"]
