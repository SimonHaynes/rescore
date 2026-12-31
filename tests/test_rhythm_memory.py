import numpy as np
import pytest

torch = pytest.importorskip("torch")

from rescore.transcriber import nextnote


def line(onsets, pitches=None, lengths=None):
    onsets = np.asarray(onsets)
    n = len(onsets)
    pitches = np.asarray(pitches if pitches is not None else np.arange(n) + 60)
    lengths = np.asarray(lengths if lengths is not None else np.full(n, 24))
    return nextnote.Line(
        onsets,
        lengths,
        pitches,
        onsets % 96,
        np.full(n, 96),
        np.ones((n, 12), dtype=np.float32),
        40,
    )


def state_rows(n, width=4):
    return np.eye(n, width, dtype=np.float32)


@pytest.mark.parametrize("head", ["step", "leap", "length"])
def test_nearby_examples_do_not_change_distribution(head):
    tune = line([0, 24, 48], [60, 62, 65], [24, 12, 36])
    states = state_rows(3)
    memory = nextnote.Memory(neighbours=4, apart=192)
    memory.add(states, tune, [1, 1, 1])
    memory.freeze()
    uniform = np.full((3, nextnote.FIELDS[head]), -np.log(nextnote.FIELDS[head]))
    actual = memory.blend(uniform, states, tune.onset, head)
    assert np.allclose(actual, uniform)


@pytest.mark.parametrize("head", ["step", "leap", "length"])
def test_distant_trusted_example_boosts_target_for_each_head(head):
    tune = line([0, 24, 72], [60, 62, 65], [24, 48, 12])
    states = state_rows(3)
    memory = nextnote.Memory(neighbours=2, apart=48, temperature=0.1)
    memory.add(states, tune, [1, 1, 1])
    memory.freeze()
    target = nextnote.encode(tune)[head][2]
    uniform = np.full((3, nextnote.FIELDS[head]), -np.log(nextnote.FIELDS[head]))
    actual = memory.blend(uniform, states, np.array([1000, 1024, 1072]), head)
    assert actual[2, target] > uniform[2, target]


def test_zero_trust_rows_do_not_crowd_out_trusted_neighbour():
    tune = line([0, 24, 48, 72], [60, 61, 62, 70])
    states = state_rows(4)
    states[3] = states[1] + 0.05 * states[3]
    memory = nextnote.Memory(neighbours=1, apart=48, temperature=0.1)
    memory.add(states, tune, [0, 0, 0, 1])
    memory.freeze()
    uniform = np.full((3, nextnote.INTERVALS), -np.log(nextnote.INTERVALS))
    actual = memory.blend(uniform, states[1:], np.array([1000, 1024, 1048]), "leap")
    target = nextnote.encode(tune)["leap"][3]
    assert actual[0, target] > uniform[0, target]


@pytest.mark.parametrize("trust", [[0, 0, 0], [1]])
def test_empty_effective_or_single_note_memory_is_safe(trust):
    tune = line([0, 24, 48][: len(trust)], [60, 62, 64][: len(trust)])
    states = state_rows(len(trust))
    memory = nextnote.Memory(neighbours=1)
    memory.add(states, tune, trust)
    memory.freeze()
    uniform = np.full((2, nextnote.FIELDS["step"]), -np.log(nextnote.FIELDS["step"]))
    actual = memory.blend(
        uniform, np.zeros((2, 4), dtype=np.float32), np.array([500, 524]), "step"
    )
    assert np.isfinite(actual).all()
    assert np.allclose(np.exp(actual).sum(1), 1)


def test_score_with_memory_returns_finite_normalized_three_head_outputs():
    model = nextnote.build(width=24, layers=1, heads=4, dropout=0).eval()
    tune = line([0, 24, 48, 72], [60, 62, 65, 64], [24, 12, 48, 24])
    memory = nextnote.Memory(neighbours=2)
    memory.add(state_rows(4, 24), tune, [1, 1, 1, 1])
    memory.freeze()
    result = nextnote.score(model, tune, memory)
    assert result["step"][0] == result["leap"][0] == result["length"][0] == 0
    for head in ("step", "leap", "length"):
        probs = np.exp(result["distributions"][head])
        assert np.isfinite(probs).all()
        assert np.allclose(probs.sum(1), 1)


def test_four_bar_holdout_excludes_all_parts_and_keeps_distant_repetition():
    from benchmarks.rhythm_memory import outside

    tune = line([0, 24, 48])
    later = line([384, 408, 432])
    examples = [
        (0, tune, state_rows(3)),
        (0, tune, state_rows(3)),
        (1, later, state_rows(3)),
    ]
    memory = outside(0, examples)
    assert memory._onsets.tolist() == [408, 432]
    assert outside(1, examples)._onsets.tolist() == [24, 48, 24, 48]


def test_damage_does_not_change_scored_line():
    from benchmarks.rhythm_memory import damage

    tune = line(np.arange(40) * 24)
    before = nextnote.encode(tune)
    rough = damage(tune, np.random.default_rng(49))
    assert not rough.tones.any()
    assert len(rough.pitch) < len(tune.pitch)
    for key, value in nextnote.encode(tune).items():
        np.testing.assert_array_equal(value, before[key])


def test_audio_comparison_keeps_one_to_one_starts_and_requires_history():
    from benchmarks.rhythm_audio import measure

    target = nextnote.time_class(24)
    logp = np.full(len(nextnote.TIMES), -10.0)
    logp[target] = 0
    notes = [
        {"start": 0.0, "end": 0.5, "pitch": 57},
        {"start": 0.5, "end": 1.0, "pitch": 60, "lengths": (logp, logp)},
        {"start": 0.51, "end": 1.5, "pitch": 60, "lengths": (logp, logp)},
        {"start": 1.0, "end": 1.5, "pitch": 68, "lengths": (logp, logp)},
    ]
    truth = [(0, 0.5, 57), (0.51, 1.01, 60), (1, 1.5, 69)]
    row = measure(notes, np.arange(5) / 2, truth)
    assert row["matched"] == 2 and row["scored"] == 1
    assert set(row["top1"].values()) == {100.0}


def test_resume_uses_verified_pieces_and_rebuilds_only_damage(tmp_path, monkeypatch):
    import gzip
    import json

    from benchmarks import rhythm_memory as study

    monkeypatch.setattr(study.tm, "EVENTS", tmp_path)
    monkeypatch.setattr(nextnote, "WEIGHTS", tmp_path / "weights")
    nextnote.WEIGHTS.write_bytes(b"weights")
    monkeypatch.setattr(nextnote, "load", lambda: object())
    calls = []

    def fake_measure(model, piece):
        calls.append(piece["id"])
        return {
            "id": piece["id"],
            "n": 10,
            "scores": {
                f"{head}/{variant}/{metric}": 0.5
                for head in study.HEADS
                for variant in ("C", "CD")
                for metric in ("bits", "top1")
            },
        }

    monkeypatch.setattr(study, "measure", fake_measure)
    with gzip.open(tmp_path / "dev-000.jsonl.gz", "wt") as fp:
        for i, group in enumerate(["a", "a", "b"]):
            print(
                json.dumps({"id": str(i), "group": group, "bars": list(range(16))}),
                file=fp,
            )
    root = tmp_path / "cache"
    study.run(root, 1, False)
    study.run(root, 2, True)
    assert calls == ["0"]
    study.run(root, 2, False)
    study.run(root, 2, False)
    assert calls == ["0", "2"]
    rows = [p for p in root.glob("*/*.json") if not p.name.startswith("summary")]
    assert len(rows) == 2
    rows[0].write_text("damaged")
    study.run(root, 2, False)
    assert len(calls) == 3
