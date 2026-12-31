import pytest

from benchmarks.part_metrics import deal, family, score, summary


def part(notes, program=0):
    return {
        "name": str(program),
        "program": program,
        "family": family(program),
        "notes": [[a, b, p, 1.0] for a, b, p in notes],
    }


def piece():
    high = [(0.0, 0.5, 72), (0.5, 1.0, 72), (1.0, 2.0, 76)]
    low = [(0.0, 1.0, 36), (1.0, 2.0, 43)]
    return {"parts": [part(high, 40), part(low, 70)]}


def test_matching_is_maximum_rather_than_greedy():
    # Nearest-first pairs 1.00 with 1.04 and strands the other two notes.
    ref = {"parts": [part([(1.0, 1.2, 60), (1.06, 1.2, 60)])]}
    est = {"parts": [part([(0.955, 1.2, 60), (1.04, 1.2, 60)])]}
    result = score(ref, est)
    assert result["f1"] == result["part_f1"] == 100


def test_perfect_transcription():
    result = score(piece(), piece())
    for key in (
        "precision",
        "recall",
        "f1",
        "merged_f1",
        "repeat_recall",
        "low_recall",
        "part_f1",
        "instrument_f1",
        "duration_accuracy",
    ):
        assert result[key] == 100, key
    assert result["part_count_error"] == 0 and result["duration_ratio"] == 1


def test_swapped_notes_only_cost_part_accuracy():
    est = piece()
    a, b = est["parts"]
    moved_a, moved_b = a["notes"].pop(0), b["notes"].pop(0)
    a["notes"].append(moved_b)
    b["notes"].append(moved_a)
    result = score(piece(), est)
    assert result["f1"] == 100
    assert result["part_f1"] == pytest.approx(60)


def test_wrong_family():
    est = piece()
    est["parts"][1].update(program=33, family=family(33))
    result = score(piece(), est)
    assert result["part_f1"] == 100
    assert result["instrument_f1"] == pytest.approx(60)


def test_unisons_count_once_only_when_pooled():
    ref = {"parts": [part([(0.0, 1.0, 60)]), part([(0.0, 1.0, 60)])]}
    result = score(ref, {"parts": [ref["parts"][0]]})
    assert result["f1"] == 100
    assert result["part_f1"] == pytest.approx(200 / 3)
    assert result["part_count_error"] == 1
    ref["parts"][1] = part([(0.02, 1.0, 60)])
    result = score(ref, {"parts": [ref["parts"][0]]})
    assert result["merged_f1"] == 100 and result["recall"] == 50


def test_family_boundaries():
    assert family(43) == family(48) == "strings"
    assert family(68) == family(73) == "woodwind"
    assert (family(0), family(32), family(52), family(81)) == (
        "keyboard",
        "bass",
        "voice",
        "synth",
    )


def test_summary_resamples_compositions():
    a = [{"composition": c, "f1": v} for c, v in [("x", 60), ("x", 80), ("y", 90)]]
    b = [{**r, "f1": r["f1"] - 10} for r in a]
    result = summary(a, b, samples=200)
    assert result["mean"]["f1"] == pytest.approx(230 / 3)
    assert result["difference"]["f1"] == {"mean": 10, "low": 10, "high": 10}


def test_dealing_from_the_top():
    notes = [[0.0, 1, 48, 1], [0.01, 1, 72, 1], [1.0, 2, 60, 1]]
    top, bottom = (p["notes"] for p in deal(notes, 2)["parts"])
    assert [n[2] for n in top] == [72, 60] and [n[2] for n in bottom] == [48]
