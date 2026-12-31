"""One-to-one retention of supplied note starts in their assigned parts."""

import argparse
import json
from collections import Counter
from pathlib import Path

from rescore.arranger.templates import arrange, plan
from rescore.arranger.review import review, revise
from rescore.score.sheet import DIV
from benchmarks.preprocess import _fixture


def sheet():
    s = _fixture()
    s.update(bpm=120, energy=0.6, title="retention", fifths=0, mode="major")
    for b in s["bars"]:
        root = b["bass"][0][2] % 12
        b.update(
            energy=0.6,
            chords=[[0, root, "min" if root == 9 else "maj", root]],
            bass_support=[1.0],
            response_support=[1.0, 1.0],
        )
        b["texture"] = {"level": 0.6, "density": 8, "accents": [1, 0.5, 0.5, 0.5] * 4}
    return s


def measure(s, layout, score):
    width = s["meter"] * DIV
    result = {}
    for mod, key in ((128, "exact"), (12, "pitch_class")):
        available = Counter(
            (player, t, p % mod)
            for player, part in score["parts"].items()
            for t, d, p in part["notes"]
        )
        for label, role in [("bass", "bass"), ("response", "inner")]:
            true = hit = 0
            for i, b in enumerate(s["bars"]):
                section = next(
                    v for v in reversed(layout["sections"]) if v["bar"] <= i + 1
                )
                player = next(
                    (k for k, v in section["roles"].items() if v in (role, "keyboard")),
                    None,
                )
                for t, d, p in b[label]:
                    true += 1
                    event = (player, i * width + t, p % mod)
                    if available[event]:
                        available[event] -= 1
                        hit += 1
            result[role + "_attacks"] = true
            result[role + "_" + key] = hit
    return result


def run(joint=True):
    s = sheet()
    if joint:
        s["phrase_tracking"] = {"related_bars": 4}
    layout = plan(s, ability="advanced", lead="fl")
    score = arrange(s, layout)
    report = review(score)
    if report["warnings"] or report["errors"]:
        candidate = revise(score)
        other = review(candidate)
        if not other["errors"] and len(other["warnings"]) < len(report["warnings"]):
            score, report = candidate, other
    r = measure(s, layout, score)
    return {
        "recording": "known parts",
        "joint": joint,
        **r,
        "warnings": report["warnings"],
    }


def reports(version):
    for folder in sorted(Path("output").glob(f"*/*-{version}.work")):
        s, layout, score = [
            json.loads((folder / file).read_text())
            for file in ("sheet.json", "plan.json", "score.json")
        ]
        yield {
            "recording": folder.parent.name,
            "version": version,
            **measure(s, layout, score),
        }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", nargs="+", default=["v8", "v9"])
    print(json.dumps(run(False)))
    print(json.dumps(run()))
    for version in parser.parse_args().version:
        for row in reports(version):
            print(json.dumps(row))
