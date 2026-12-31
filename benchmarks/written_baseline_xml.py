"""Recreate and evaluate the cached-map, unlabelled legacy MusicXML baseline."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

# Set these before importing numpy, scipy, Dettato, or any benchmark modules.
for _thread_var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_thread_var] = "1"

from rescore.transcriber import extract, pretrained
from rescore.score import partscore
from benchmarks import written_xml
from benchmarks.written_eval import (
    WORK,
    baseline_notes,
    beat_grid,
    frozen_path,
    maps,
    measured,
    records,
    reference,
    save,
    summarize,
)
from benchmarks.written_metrics import written_metrics
from benchmarks.written_parts import part_metrics
from benchmarks.written_symbolic import symbolic

LEGACY = WORK / "legacy"


def _digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _score_events(score, arranged):
    """Attach original seconds to each actual assembled line event by tick/pitch."""
    events = []
    end = score["bars"] * score["beats"] * extract.DIV
    for score_part in score["parts"]:
        part_index = int(score_part["id"].removeprefix("p")) - 1
        source_part = arranged[part_index]
        lines = []
        for source_line in source_part["lines"]:
            notated = extract.notate(source_line, end)
            if not notated:
                continue
            lookup = {}
            for note in source_line:
                key = (note["tick"], note["pitch"])
                if key not in lookup or lookup[key]["odds"] < note["odds"]:
                    lookup[key] = note
            line_events = []
            for (on, duration, pitch), _ in notated:
                source = lookup[on, pitch]
                line_events.append(
                    {
                        **source,
                        "part": score_part["id"],
                        "quarter": on / extract.DIV,
                        "duration": duration / extract.DIV,
                    }
                )
            lines.append(line_events)
        actual = score_part["lines"]
        if len(lines) != len(actual):
            raise ValueError(f"line mapping changed for {score_part['id']}")
        for mapped, written_line in zip(lines, actual, strict=True):
            if [
                (
                    round(e["quarter"] * extract.DIV),
                    e["duration"] * extract.DIV,
                    e["pitch"],
                )
                for e in mapped
            ] != [tuple(n) for n in written_line]:
                raise ValueError(f"event mapping changed for {score_part['id']}")
            events.extend(mapped)
    return events


def _assemble(row, net):
    grid = beat_grid(row)
    beat_count = len(grid["beats"]) - 1
    meter = int(grid["meter"])
    bars, remainder = divmod(beat_count, meter)
    if remainder:
        raise ValueError(f"{row['id']}: cached beat grid does not end on a bar")
    neural = maps(row)
    notes = baseline_notes(net, neural)
    if not notes:
        raise ValueError(f"{row['id']}: no notes from frozen maps")
    extract.snap(notes, grid["beats"])
    arranged = extract.arrange_parts(notes)
    sheet = {
        "title": row["id"],
        "bars": [{} for _ in range(bars)],
        "meter": meter,
        "bpm": grid["bpm"],
        "beats": grid["beats"],
        "fifths": 0,
        "mode": "major",
        "changes": [],
    }
    score = extract.assemble(sheet, arranged)
    score["fifths"], score["mode"] = 0, "major"
    if "tempo_marks" in score:
        raise AssertionError("legacy baseline must not add explicit tempo marks")
    events = _score_events(score, arranged)
    return grid, score, events


def diagnostics(ref, events):
    return {
        **written_metrics(ref, events),
        **part_metrics(ref, events),
        **symbolic(ref, events),
    }


def process(row, net, folder):
    grid, score, events = _assemble(row, net)
    path = folder / f"{row['id']}.musicxml"
    folder.mkdir(parents=True, exist_ok=True)
    report = partscore.export(score, path)
    audit = written_xml.audit(path, score)
    if audit["errors"]:
        raise ValueError(f"{row['id']}: XML errors {audit['errors'][:3]}")
    printed = written_xml.read_back(path, score, events)
    ref = reference(row)
    scores = {
        "draft": diagnostics(ref, events),
        "xml": diagnostics(ref, printed),
        "notation": {
            "retained": 100 * audit["exact_fraction"],
            "parts": audit["parts"],
            "tempo_marks": audit["printed_tempo_marks"],
            "snapped": report["snapped"],
            "ties": audit["ties"],
            "short_rests": audit["short_rests"],
            "tuplets": audit["tuplet_notes"],
            "warnings": len(audit["warnings"]),
        },
    }
    save(path.with_suffix(".json"), score)
    save(path.with_suffix(".events.json"), {"draft": events, "xml": printed})
    cache = frozen_path(row)
    meta = {
        "recording": row,
        "map_cache": str(cache),
        "map_cache_sha256": _digest(cache),
        "beat_grid": grid,
        "reference": row["reference"],
        "divisions": extract.DIV,
        "key": {"fifths": 0, "mode": "major"},
        "tempo_marks": None,
        "thresholds": {k: net.th[k] for k in ("on_th", "v2_th", "fr_th")},
        "files": {
            "musicxml": path.name,
            "score": path.with_suffix(".json").name,
            "events": path.with_suffix(".events.json").name,
        },
    }
    save(path.with_suffix(".meta.json"), meta)
    result = measured(row, scores)
    result["files"] = meta["files"]
    return result


def evaluate(split="dev", *, resume=False):
    net = pretrained.load()
    net.th = {**net.th, "on_th": 0.08, "v2_th": 0.12, "fr_th": 0.25}
    folder = LEGACY / split
    result = []
    rows = records(split)
    digest = hashlib.sha256()
    for module in (Path(__file__), Path(extract.__file__), Path(partscore.__file__),
                   Path(written_xml.__file__), WORK / "corpus.json"):
        digest.update(module.read_bytes())
    version = digest.hexdigest()
    for index, row in enumerate(rows, 1):
        print(f"{index}/{len(rows)} {row['id']}", flush=True)
        checkpoint = folder / (row["id"] + ".metrics.json")
        item = json.loads(checkpoint.read_text()) if resume and checkpoint.exists() else {}
        if item.get("version") != version:
            item = process(row, net, folder)
            item["version"] = version
            save(checkpoint, item)
        result.append(item)
        current = item["scores"]
        print(
            row["id"],
            "draft",
            round(current["draft"]["joint_f1"], 3),
            "xml",
            round(current["xml"]["joint_f1"], 3),
            "retained",
            round(current["notation"]["retained"], 3),
            "snapped",
            current["notation"]["snapped"],
            flush=True,
        )
    summary = summarize(result)
    payload = {
        "summary": summary,
        "recordings": result,
        "config": {
            "baseline": "written_eval.baseline_notes + extract.snap/arrange_parts/assemble",
            "split": split,
            "map_source": "existing frozen Dettato maps; no audio map inference",
            "divisions": extract.DIV,
            "fifths": 0,
            "mode": "major",
            "tempo_marks": None,
            "thresholds": {k: net.th[k] for k in ("on_th", "v2_th", "fr_th")},
        },
    }
    save(WORK / f"legacy-{split}.json", payload)
    for group, values in summary.items():
        print(
            group,
            "draft",
            values["draft"]["joint_f1"],
            "xml",
            values["xml"]["joint_f1"],
            "retained",
            values["notation"]["retained"],
            "snapped",
            values["notation"]["snapped"],
            flush=True,
        )
    return payload


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--split", choices=("dev", "regression", "transfer"), default="dev"
    )
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    evaluate(args.split, resume=args.resume)


if __name__ == "__main__":
    main()
