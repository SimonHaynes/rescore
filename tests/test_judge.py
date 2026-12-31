import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("sklearn")

from rescore.transcriber import chords, extract, judge, nextnote, progression  # noqa: E402
from benchmarks import train_judge  # noqa: E402


def recording(seed):
    """Two instruments with true notes well heard and stray notes faintly heard."""
    rng = np.random.default_rng(seed)
    real, stray = [], []
    for t in range(48):
        real.append((t * 0.5, 0.45, 72 + [0, 2, 4, 5, 7, 5, 4, 2][t % 8], "violin", 40))
        if t % 2 == 0:
            real.append((t * 0.5, 0.95, 48 + [0, 5, 7, 0][t // 2 % 4], "cello", 42))
        if rng.random() < 0.5:
            stray.append((t * 0.5, 0.1, int(rng.integers(50, 85)), "violin", 40))
    notes = []
    for group, low, high in ((real, 0.5, 0.95), (stray, 0.05, 0.5)):
        for start, length, pitch, name, program in group:
            p = float(rng.uniform(low, high))
            notes.append({
                "start": start, "end": start + length, "pitch": pitch,
                "instrument": name, "program": program, "heard": p, "named": p,
                "label": 0.9, "real": group is real,
            })  # fmt: skip
    notes.sort(key=lambda n: (n["start"], n["pitch"]))
    reference = {"parts": [
        {"name": n, "program": p, "family": "strings",
         "notes": [[s, s + d, q, 1] for s, d, q, m, _ in real if m == n]}
        for n, p in (("violin", 40), ("cello", 42))
    ]}  # fmt: skip
    return {
        "name": str(seed), "notes": notes, "reference": reference, "meter": 4,
        "truth": [[s, s + d, q, 1] for s, d, q, *_ in real], "real": np.array([n.pop("real") for n in notes]),
        "beats": list(np.arange(0, 24.5, 0.5)),
    }  # fmt: skip


@pytest.fixture(scope="module")
def models():
    torch.manual_seed(0)
    downs = np.tile([1, 0, 0, 0], 8)
    moves = progression.fit([(np.repeat([0, 5, 7, 0], 8), downs, np.zeros(32, int))])
    return {"chords": (chords.build().eval(), moves), "nextnote": nextnote.build().eval()}


def test_every_stage_trains_and_scores(models, capsys):
    data = [recording(s) for s in range(4)]
    model, folds = train_judge.train(data, models)
    rows = train_judge.evaluate(data, model, models)
    rows |= train_judge.held_out(data, folds)
    capsys.readouterr()
    for stage in judge.STAGES:
        assert np.mean([r["f1"] for r in rows["+ " + stage]]) > 90
    final = rows["+ song"][0]
    assert final["part_count_error"] == 0 and final["instrument_f1"] > 85


def test_saved_judge_decides_the_same_way(models, tmp_path):
    data = [recording(s) for s in range(3)]
    model, folds = train_judge.train(data, models)
    model.save(tmp_path / "judge.npz")
    again = judge.Judge.load(tmp_path / "judge.npz")
    d = data[0]
    args = d["notes"], d["beats"], d["meter"], extract.players, models
    a, level = judge.decide(model, *args, list(judge.STAGES))
    b, _ = judge.decide(again, *args, list(judge.STAGES))
    assert np.allclose(a, b) and 0.2 <= level <= 0.75


def test_voices_of_one_piano_are_one_reference_part():
    part = {"family": "x", "notes": [[0, 1, 60, 1]]}
    names = [("Piano", 0), ("Piano 2", 0), ("Violin", 40), ("Violin 2", 40)]
    reference = {"parts": [{"name": n, "program": p, **part} for n, p in names]}
    merged = train_judge.together(reference)["parts"]
    assert [p["name"] for p in merged] == ["Piano", "Violin", "Violin 2"]
    assert len(merged[0]["notes"]) == 2
