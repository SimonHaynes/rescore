import json

import numpy as np

from benchmarks import abcd


def line(*notes):
    return list(notes)


def test_cases_encode_targets_ties_and_gaps_without_cross_line_examples():
    first = line((0.0, 1.0, 60), (1.0, 0.5, 62), (1.5, 0.5, 65))
    second = line((0.0, 1.0, 48), (1.0, 0.5, 50), (2.0, 0.25, 53))

    first_cases = list(abcd.cases(first))
    second_cases = list(abcd.cases(second))
    assert len(first_cases) == len(second_cases) == 1
    keys, target = first_cases[0]
    assert target == {"interval": 28, "duration": 12}
    assert keys[-1].endswith("/0")  # adjacent onset: no gap

    gap_keys, _ = next(iter(abcd.cases(second)))
    assert gap_keys[-1].endswith("/1")


def test_cases_do_not_leak_future_notes():
    prefix = line((0.0, 1.0, 60), (1.0, 0.5, 62), (1.5, 0.5, 65))
    changed_future = prefix + [(2.0, 9.0, 12)]
    assert next(iter(abcd.cases(prefix))) == next(iter(abcd.cases(changed_future)))


def test_distribution_is_normalized_and_smooths_unseen_values():
    table = {"0": {"25": 2}, "*": {"26": 1}}
    for contexts in (["never-seen"], ["0"], ["0", "never-seen"], ["*"]):
        probs = abcd.distribution(table, 51, contexts)
        assert np.isclose(probs.sum(), 1)
        assert np.all(probs > 0)
    assert np.argmax(abcd.distribution(table, 51, ["never-seen"])) == 0


def test_train_keeps_lines_separate_and_evaluate_has_expected_counts():
    lines = [
        line((0.0, 1.0, 60), (1.0, 0.5, 62), (1.5, 0.5, 65)),
        line((0.0, 1.0, 48), (1.0, 0.5, 50), (2.0, 0.25, 53)),
    ]
    model = abcd.train(lines)
    assert sum(model["duration"]["*"].values()) == 2
    result = abcd.evaluate(model, lines)
    assert {v["n"] for v in result.values()} == {2}


def test_checkpoint_reuses_invalidates_and_recovers_malformed_files(tmp_path):
    destination = tmp_path / "checkpoint.json"
    calls = []

    def build():
        calls.append(1)
        return {"value": len(calls)}

    assert abcd.checkpoint(destination, "a", build) == {"value": 1}
    assert abcd.checkpoint(destination, "a", build) == {"value": 1}
    assert len(calls) == 1
    assert abcd.checkpoint(destination, "b", build) == {"value": 2}
    assert len(calls) == 2

    record = json.loads(destination.read_text())
    record["result"]["value"] = 99
    destination.write_text(json.dumps(record))
    assert abcd.checkpoint(destination, "b", build) == {"value": 3}
    destination.write_text("not json")
    assert abcd.checkpoint(destination, "b") is None
    assert abcd.checkpoint(destination, "b", build) == {"value": 4}
