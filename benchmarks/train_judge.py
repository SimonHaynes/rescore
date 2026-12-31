"""Fit and compare the note-judging stages on rendered scores and real recordings."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from rescore.transcriber import extract, judge, labelled
from benchmarks import part_data
from benchmarks.label_runs import ORCHESTRA, ROOT
from benchmarks.part_metrics import _matches, _pool, family, score, summary

CACHE = Path.home() / ".cache/rescore/judge"
OUT = Path("benchmarks/extract.jsonl")


def material(split, model="small"):
    """(name, audio path, reference, instruments to allow) for a test collection."""
    if split == "phenicx":
        for work in ("beethoven", "bruckner", "mahler", "mozart"):
            path = ROOT / f"{work}.wav"
            yield work, path, part_data.phenicx(work)[2], ORCHESTRA
        return
    for audio, ref in part_data.rendered_set(split, 16):
        yield audio.stem, audio, json.loads(Path(ref).read_text()), None


def timing(path):
    """Beats from the recording itself, never from the reference."""
    from rescore.transcriber.lead_sheet import analyze

    dest = CACHE / "beats" / (path.stem + ".json")
    if not dest.is_file():
        dest.parent.mkdir(parents=True, exist_ok=True)
        sheet = analyze(path, detector="basic")
        dest.write_text(json.dumps({k: sheet[k] for k in ("beats", "meter")}))
    return json.loads(dest.read_text())


def claim(notes, truth, tolerance=0.05):
    """Label candidates. The strongest one near a true note claims it.

    Matching in time order instead can call a weak double right and the real note
    wrong, which taught an earlier judge to distrust repeated notes.
    """
    free = defaultdict(list)
    for start, _, pitch, *_ in truth:
        free[pitch].append(start)
    real = np.zeros(len(notes), bool)
    strength = [-max(n["heard"], n["named"]) for n in notes]
    for i in np.argsort(strength, kind="stable"):
        starts, at = free[notes[i]["pitch"]], notes[i]["start"]
        near = min(starts, key=lambda t: abs(t - at), default=None)
        if near is not None and abs(near - at) <= tolerance:
            starts.remove(near)
            real[i] = True
    return real


def gather(split, model="small", second=True):
    """Candidates and labels for each recording."""
    from rescore.transcriber.audio import decode

    out = []
    for name, path, reference, allowed in material(split):
        plain = extract.pooled(decode(path), eager=True)
        named = labelled.listen(path, model, allowed)
        if second and allowed is None:
            chosen = labelled.present(named)
            named = labelled.listen(path, model, chosen) if chosen else named
        notes = extract.fuse(plain, named)
        truth = _pool(reference["parts"])
        real = claim(notes, truth)
        extract.adopt(notes)
        out.append(
            {"name": name, "notes": notes, "reference": reference, "truth": truth,
             "real": real, **timing(path)}
        )  # fmt: skip
        reach = 100 * real.sum() / max(1, len(truth))
        print(name[:24], len(notes), "candidates reach", round(reach, 1), flush=True)
    return out


def fit(x, y):
    from sklearn.linear_model import LogisticRegression

    mean, scale = x.mean(0), x.std(0) + 1e-6
    model = LogisticRegression(C=0.3, max_iter=2000).fit((x - mean) / scale, y)
    return {
        "mean": mean, "scale": scale, "weights": model.coef_[0],
        "bias": model.intercept_[0],
    }  # fmt: skip


def f1(odds, item, level):
    kept = [
        [n["start"], n["end"], n["pitch"], 1]
        for n, p in zip(item["notes"], odds, strict=True)
        if p >= level
    ]
    hits = len(_matches(item["truth"], kept, 0.05))
    return 200 * hits / max(1, len(kept) + len(item["truth"]))


def threshold(all_odds, data):
    levels = np.arange(0.2, 0.75, 0.02)
    curve = [
        np.mean([f1(o, d, v) for o, d in zip(all_odds, data, strict=True)])
        for v in levels
    ]
    return float(levels[int(np.argmax(curve))]), float(max(curve))


def train(data, models):
    """Each stage sees odds predicted by models that never saw that recording."""
    tables, odds, folds = {}, [None] * len(data), {}
    for stage in judge.STAGES:
        rows = []
        for d, o in zip(data, odds, strict=True):
            if stage == "chords":
                for n, p in zip(d["notes"], o, strict=True):
                    n["odds"] = p
                extract.snap(d["notes"], d["beats"])
            rows.append(
                judge.evidence(
                    stage, d["notes"], o, d["beats"], d["meter"], extract.players, models
                )
            )
        fresh = []
        for i in range(len(data)):
            others = [j for j in range(len(data)) if j != i]
            part = fit(
                np.concatenate([rows[j] for j in others]),
                np.concatenate([data[j]["real"] for j in others]),
            )
            fresh.append(
                judge.Judge({f"{stage}_{k}": v for k, v in part.items()})(stage, rows[i])
            )
        odds = fresh
        level, value = threshold(odds, data)
        # For reporting, each recording's cut-off comes from the others only.
        folds[stage] = [
            (o, threshold(*zip(*[(odds[j], data[j]) for j in range(len(data)) if j != i],
                               strict=True))[0])
            for i, o in enumerate(odds)
        ] if len(data) > 1 else []  # fmt: skip
        part = fit(np.concatenate(rows), np.concatenate([d["real"] for d in data]))
        tables |= {f"{stage}_{k}": v for k, v in part.items()}
        tables[f"{stage}_threshold"] = level
        weights = dict(zip(judge.STAGES[stage], part["weights"].round(2), strict=True))
        print(stage, "dev F1", round(value, 2), "at", round(level, 2), flush=True)
        print("  ", {k: float(v) for k, v in weights.items()})
    return judge.Judge(tables), folds


def as_estimate(notes, odds, level):
    kept = [{**n, "odds": float(p)} for n, p in zip(notes, odds, strict=True)
            if p >= level]  # fmt: skip
    extract.prune(kept)
    parts = extract.arrange_parts(kept) if kept else []
    return {
        "parts": [
            {"name": p["name"], "program": p["program"], "family": family(p["program"]),
             "notes": [[n["start"], n["end"], n["pitch"], n["odds"]]
                       for line in p["lines"] for n in line]}
            for p in parts
        ]
    }  # fmt: skip


def together(reference):
    """Voices written for one player of a chordal instrument count as one part."""
    merged = {}
    for i, p in enumerate(reference["parts"]):
        base = p["name"].rsplit(" ", 1)
        name = base[0] if len(base) == 2 and base[1].isdigit() else p["name"]
        chordal = p["program"] < 32 or p["program"] == 46
        key = (name, p["program"]) if chordal else i
        if key in merged:
            merged[key]["notes"] = sorted(merged[key]["notes"] + p["notes"])
        else:
            merged[key] = {**p, "notes": list(p["notes"])}
    return {"parts": list(merged.values())}


def evaluate(data, model, models):
    from benchmarks.part_metrics import deal

    rows = defaultdict(list)
    for d in data:
        reference = together(d["reference"])
        notes = d["notes"]
        plain = [
            [n["start"], n["end"], n["pitch"], n["heard"]]
            for n in notes
            if n["heard"] >= 0.25
        ]
        found = {"dettato, pitch order, told part count": deal(
            plain, len(reference["parts"]))}  # fmt: skip
        heard = [{**n, "odds": n["named"]} for n in notes if n["named"] > 0]
        found["muscriptor alone"] = as_estimate(heard, [1] * len(heard), 0)
        stages, odds = [], None
        for stage in judge.STAGES:
            stages.append(stage)
            table = judge.evidence(
                stage, notes, odds, d["beats"], d["meter"], extract.players, models
            )
            odds = model(stage, table)
            if stage == "sound":
                for n, p in zip(notes, odds, strict=True):
                    n["odds"] = p
                extract.snap(notes, d["beats"])
            found["+ " + stage] = as_estimate(notes, odds, model.threshold(stage))
        for name, estimate in found.items():
            rows[name].append({"work": d["name"], **score(reference, estimate)})
    return rows


def held_out(data, folds):
    """Score each recording with weights and cut-offs learned from the others."""
    from benchmarks.part_metrics import deal

    rows = defaultdict(list)
    for i, d in enumerate(data):
        reference, notes = together(d["reference"]), d["notes"]
        loud = [n["heard"] >= 0.25 for n in notes]
        plain = [[n["start"], n["end"], n["pitch"], n["heard"]]
                 for n, k in zip(notes, loud, strict=True) if k]  # fmt: skip
        found = {
            "dettato, pitch order, told part count": deal(
                plain, len(reference["parts"])),
            "dettato + labels": as_estimate(notes, loud, 1),
            **{"+ " + k: as_estimate(notes, *v[i]) for k, v in folds.items()},
        }  # fmt: skip
        for name, estimate in found.items():
            rows[name].append({"work": d["name"], **score(reference, estimate)})
    return rows


KEYS = ("f1", "part_f1", "instrument_f1", "part_count_error", "duration_accuracy",
        "repeat_recall", "low_recall")  # fmt: skip


def report(split, rows):
    records, previous = [], None
    for name, values in rows.items():
        mean = summary(values)["mean"]
        record = {"split": split, "system": name}
        record |= {k: round(mean[k], 2) for k in KEYS if mean.get(k) is not None}
        if previous:
            gap = summary(values, rows[previous])["difference"]
            record["gain"] = {k: gap[k] for k in ("f1", "part_f1") if k in gap}
        records.append(record)
        previous = name
        print(json.dumps(record), flush=True)
    records += [{"split": split, "system": n, **r} for n, v in rows.items() for r in v]
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", action="store_true")
    parser.add_argument("--real", metavar="MODEL", help="Fit on real orchestras instead")
    parser.add_argument("--evaluate", nargs="*", default=[])
    args = parser.parse_args()
    models = judge.load_models()
    if args.train:
        train(gather("dev"), models)[0].save(judge.WEIGHTS)
    records = []
    if args.real:
        data = gather("phenicx", args.real)
        fitted, folds = train(data, models)
        fitted.save(judge.WEIGHTS)
        records += report(f"phenicx held out, {args.real}", held_out(data, folds))
    for split in args.evaluate:
        rows = evaluate(gather(split), judge.Judge.load(), models)
        records += report(split, rows)
    if records:
        out = OUT.with_name("extract-real.jsonl") if args.real else OUT
        out.write_text("".join(json.dumps(r) + "\n" for r in records))


if __name__ == "__main__":
    main()
