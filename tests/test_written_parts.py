from benchmarks.written_parts import family, part_metrics
from benchmarks.written_parts import _normal_instrument


def event(start, pitch, part, instrument):
    return {"start": start, "pitch": pitch, "part": part, "instrument": instrument}


def test_family_handles_bsd_bsed_names_and_common_aliases():
    cases = {
        " Violin 1 ": "strings",
        "VIOLONCELLO": "strings",
        "Contrabass": "strings",
        "Bassoon 2": "woodwind",
        "Contra Bassoon": "woodwind",
        "French Horn 3": "brass",
        "Alto Trombone": "brass",
        "Tenor Trombone": "brass",
        "Timpani": "percussion",
        "timpani": "percussion",
        "Glockenspiel": "percussion",
        "Acoustic Grand Piano": "other",
        "unknown instrument": "other",
    }
    assert {name: family(name) for name in cases} == cases
    assert _normal_instrument("Timpani") == "timpani"
    assert _normal_instrument("Violin1") == "violin"


def test_identity_and_player_number_normalization():
    reference = [event(0, 60, "Violin 1", "Violin"),
                 event(1, 62, "Violin 2", "Violin")]
    estimates = [event(0.01, 60, "lead A", "Violin 2"),
                 event(1.01, 62, "lead B", "Violin 1")]
    result = part_metrics(reference, estimates)
    assert result["family_f1"] == 100
    assert result["instrument_f1"] == 100
    assert result["part_f1"] == 100


def test_part_assignment_is_name_independent_and_one_to_one():
    reference = [event(0, 60, "Flute", "Flute"),
                 event(1, 64, "Oboe", "Oboe")]
    estimates = [event(1, 64, "unknown 1", "Oboe"),
                 event(0, 60, "unknown 2", "Flute")]
    result = part_metrics(reference, estimates)
    assert result["family_f1"] == 100
    assert result["instrument_f1"] == 100
    assert result["part_f1"] == 100
    assert result["part_match_count"] == 2

    duplicated = part_metrics(reference, estimates + [event(0, 60, "unknown 3", "Flute")])
    assert duplicated["part_match_count"] == 2
    assert duplicated["part_f1"] < 100


def test_empty_and_no_match_inputs():
    assert part_metrics([], []) == {
        "reference_count": 0,
        "estimate_count": 0,
        "family_match_count": 0,
        "instrument_match_count": 0,
        "part_match_count": 0,
        "family_f1": 0,
        "instrument_f1": 0,
        "part_f1": 0,
    }
    reference = [event(0, 60, "part 1", "Violin")]
    estimate = [event(0.2, 60, "part 1", "Violin")]
    result = part_metrics(reference, estimate, tolerance=0.05)
    assert result["family_f1"] == 0
    assert result["instrument_f1"] == 0
    assert result["part_f1"] == 0


def test_new_bsd_vocabulary_and_unison_duplicates_are_one_to_one():
    reference = [event(3.0, 48, "Contrabass", "Contrabass"),
                 event(3.0, 48, "Bassoon 1", "Bassoon")]
    estimates = [event(3.01, 48, "bass", "Double Bass")]
    result = part_metrics(reference, estimates)
    assert result["family_match_count"] == 1
    assert result["instrument_match_count"] == 1
    assert result["part_match_count"] == 1
    assert result["family_f1"] == 200 / 3
