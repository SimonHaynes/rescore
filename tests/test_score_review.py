from rescore.score.review import review


def score(parts, **overrides):
    return {"divisions": 12, "beats": 4, "beat_type": 4, "bars": 2,
            "bpm": 60, "parts": parts, **overrides}


def test_note_stats_and_short_rest_join():
    result = review(score([{"name": "Piano", "lines": [[[0, 12, 60], [15, 12, 62]]]}]))
    p = result["parts"]["Piano"]
    assert result["errors"] == []
    assert p["notes"] == 2
    assert p["unique_pitches"] == 2
    assert p["range"] == [60, 62]
    assert p["activity_fraction"] == 0.25
    assert p["max_short_gap_leap"] == 2
    assert p["longest_unbroken_seconds"] == 2.25


def test_duplicate_desk_names_match_printed_parts_without_losing_statistics(tmp_path):
    import xml.etree.ElementTree as ET

    from rescore.score.partscore import export

    parts = [
        {"name": "Flute", "id": "a", "program": 73, "lines": [[[0, 12, 50]]]},
        {"name": "Flute", "id": "b", "program": 73, "lines": [[[0, 12, 67], [12, 12, 68]]]},
        {"name": "Flute 1", "id": "c", "program": 73, "lines": [[[0, 12, 72]]]},
    ]
    data = score(parts, title="Desk names", fifths=0, mode="major")
    path = tmp_path / "desks.musicxml"
    export(data, path)
    report = review(data)
    names = [n.text for n in ET.parse(path).findall("part-list/score-part/part-name")]
    assert list(report["parts"]) == names == ["Flute 2", "Flute 3", "Flute 1"]
    assert [row["notes"] for row in report["parts"].values()] == [1, 2, 1]
    assert report["warnings"][0].startswith("Flute 2 has 1 note(s) outside")
    assert [part["name"] for part in parts] == ["Flute", "Flute", "Flute 1"]


def test_valid_chord_and_duplicates_and_malformed_note():
    result = review(score([{"name": "Flute", "program": 73,
                           "lines": [[[0, 12, 60], [0, 12, 64], ["bad"]]]}]))
    assert "Flute malformed note" in result["errors"]
    assert result["parts"]["Flute"]["maximum_simultaneous_pitches"] == 2
    assert any("polyphonic" in warning for warning in result["warnings"])


def test_overlap_and_register_and_tempo_marks():
    result = review(score([{"name": "Flute", "program": 73,
                           "lines": [[[0, 24, 50], [12, 12, 62]]]}],
                         tempo_marks=[[0, 60], [1, 120]]))
    assert any("overlapping" in error for error in result["errors"])
    assert any("outside sounding register" in warning for warning in result["warnings"])
    assert result["parts"]["Flute"]["longest_unbroken_seconds"] == 2.0


def test_pickup_bar_number_and_string_chord_warning():
    result = review(score([{"name": "Violin I", "program": 40,
                           "lines": [[[36, 12, 60], [36, 12, 64], [36, 12, 67]]]}],
                         pickup_ticks=12))
    assert any("first 3 notes at bar 0" in warning for warning in result["warnings"])


def test_48_tick_beat_durations_and_breath_cut():
    result = review({"divisions": 48, "beats": 4, "beat_type": 4, "bars": 2,
                     "beat_durations": [1.0] * 8, "parts": [
                         {"name": "Oboe", "program": 68, "breaths": [1],
                          "lines": [[[0, 192, 70]]]}]})
    assert result["parts"]["Oboe"]["longest_unbroken_seconds"] == 4.0


def test_large_leap_checks_require_short_gap_and_ignore_chords():
    result = review(score([{"name": "Flute", "program": 73, "lines": [
        [[0, 12, 60], [36, 12, 90], [48, 12, 60], [60, 12, 80], [60, 12, 84],
         [72, 12, 60]]]}]))
    assert result["parts"]["Flute"]["max_short_gap_leap"] == 30
    assert "Flute has 1 large connected leap(s), first 30 semitones at bar 2" in result["warnings"]


def test_eighth_note_meter_and_legacy_divisions_default():
    result = review({"divisions": 48, "beats": 6, "beat_type": 8, "bars": 2, "bpm": 60,
                     "tempo_marks": [[0, 60], [1, 120]], "parts": [
                         {"name": "Piano", "lines": [[[0, 144, 60]]]}]})
    assert result["errors"] == []
    assert result["parts"]["Piano"]["longest_unbroken_seconds"] == 3.0
    timed = review({"divisions": 48, "beats": 6, "beat_type": 8, "bars": 1,
                    "beat_durations": [0.5] * 6,
                    "parts": [{"name": "Piano", "lines": [[[0, 144, 60]]]}]})
    assert timed["parts"]["Piano"]["longest_unbroken_seconds"] == 3.0


def test_pickup_excludes_virtual_silence_and_rejects_early_notes():
    base = {"divisions": 48, "beats": 4, "beat_type": 4, "bars": 2,
            "pickup_ticks": 24, "parts": [{"name": "Flute", "program": 73,
                                               "lines": [[[168, 24, 72]]]}]}
    result = review(base)
    assert result["parts"]["Flute"]["activity_fraction"] == 0.1111
    base["parts"][0]["lines"][0][0][0] = 0
    assert any("invalid span" in error for error in review(base)["errors"])


def test_null_pickup_and_tempo_mark_out_of_range():
    result = review({"divisions": 12, "beats": 4, "beat_type": 4, "bars": 1,
                     "pickup_ticks": None, "tempo_marks": [[1, 100]],
                     "parts": [{"name": "Piano", "lines": [[[0, 12, 60]]]}]})
    assert result["errors"] == ["Invalid tempo mark"]
