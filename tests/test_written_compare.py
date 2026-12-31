import copy

import pytest

from benchmarks.written_compare import compare


def recording(recording_id, value, *, split="dev", reference_count=10):
    return {
        "id": recording_id,
        "split": split,
        "scores": {
            "xml": {
                "reference_count": reference_count,
                "position_f1": value,
                "written_f1": value + 1,
                "labelled_written_f1": value + 2,
                "instrument_f1": value + 3,
                "part_f1": value + 4,
            },
            "notation": {
                "snapped": 1,
                "warnings": 2,
                "tempo_marks": 3,
                "short_rests": 4,
                "tuplets": 5,
                "retained": 100 - value,
            },
        },
    }


def pipeline(rows):
    return {"recordings": rows}


def test_groups_passages_and_works_and_reports_paired_macro_and_notation():
    before_rows = [
        recording(f"BSED-03_{i}_Beethoven_Op036-01_Performer{i}", 10)
        for i in range(1, 6)
    ]
    before_rows += [
        recording("BSED-04_1_Beethoven_Op036-03_Performer", 10),
        recording("Beethoven_Op021-01_Nowlin2019", 10),
        recording("Beethoven_Op021-02_Nowlin2019", 10),
        recording("Standalone_Recording", 10),
    ]
    after_rows = copy.deepcopy(before_rows)
    for row in after_rows[:5]:
        row["scores"]["xml"]["position_f1"] += 1
    after_rows[5]["scores"]["xml"]["position_f1"] -= 2
    after_rows[6]["scores"]["xml"]["position_f1"] += 1
    after_rows[7]["scores"]["xml"]["position_f1"] += 1
    after_rows[8]["scores"]["xml"]["position_f1"] -= 1

    report = compare(pipeline(before_rows), pipeline(after_rows), samples=300, seed=7)
    metric = report["metrics"]["position_f1"]
    assert report["recordings"] == 9
    assert report["passages"] == 4
    assert metric["before_macro_mean"] == 10
    assert metric["after_macro_mean"] == pytest.approx(10 + 4 / 9)
    assert metric["delta_after_minus_before"] == pytest.approx(4 / 9)
    assert (metric["improved"], metric["tied"], metric["worse"]) == (7, 0, 2)
    assert len(metric["paired_95_percentile_interval"]) == 2
    assert report["notation"]["before"] == {
        "snapped": 9,
        "warnings": 18,
        "tempo_marks": 27,
        "short_rests": 36,
        "tuplets": 45,
        "minimum_retained": 90,
    }
    assert "Descriptive" in report["bootstrap"]["interpretation"]


def test_bootstrap_is_deterministic_for_same_seed():
    before = pipeline(
        [
            recording("BSED-03_1_A", 2),
            recording("BSED-03_2_B", 3),
            recording("BSED-04_1_C", 4),
            recording("Beethoven_Op021-01_A", 5),
            recording("Beethoven_Op021-02_B", 6),
        ]
    )
    after = copy.deepcopy(before)
    for i, row in enumerate(after["recordings"]):
        row["scores"]["xml"]["position_f1"] += i * 2 - 1
    first = compare(before, after, samples=500, seed=42)
    second = compare(before, after, samples=500, seed=42)
    assert first == second
    assert first["passages"] == 3


@pytest.mark.parametrize(
    ("mutate_before", "mutate_after", "message"),
    [
        (
            lambda b, a: b["recordings"].append(copy.deepcopy(b["recordings"][0])),
            lambda b, a: None,
            "duplicate recording id",
        ),
        (lambda b, a: None, lambda b, a: a["recordings"].pop(), "recording ids differ"),
        (
            lambda b, a: None,
            lambda b, a: a["recordings"][0].update(split="transfer"),
            "incompatible splits",
        ),
        (
            lambda b, a: None,
            lambda b, a: a["recordings"][0]["scores"]["xml"].update(reference_count=11),
            "inconsistent reference_count",
        ),
        (
            lambda b, a: None,
            lambda b, a: a["recordings"][0].update(passage="another excerpt"),
            "inconsistent passage",
        ),
    ],
)
def test_rejects_invalid_pairings(mutate_before, mutate_after, message):
    before = pipeline([recording("BSED-03_1_A", 1), recording("BSED-03_2_B", 2)])
    after = copy.deepcopy(before)
    mutate_before(before, after)
    mutate_after(before, after)
    with pytest.raises(ValueError, match=message):
        compare(before, after, samples=10)
