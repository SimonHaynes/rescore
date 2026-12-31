"""Compare two paired written-score pipeline reports with work-cluster bootstrap."""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np

METRICS = (
    "position_f1",
    "written_f1",
    "labelled_written_f1",
    "instrument_f1",
    "part_f1",
)
NOTATION_SUMS = ("snapped", "warnings", "tempo_marks", "short_rests", "tuplets")
BOOTSTRAP_SAMPLES = 10_000
SEED = 0


def _read(source: str | Path | dict[str, Any]) -> dict[str, Any]:
    if isinstance(source, dict):
        return source
    try:
        with Path(source).open(encoding="utf-8") as stream:
            data = json.load(stream)
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"cannot read pipeline JSON {source}: {exc}") from exc
    if not isinstance(data, dict):
        raise TypeError(f"pipeline JSON must contain an object: {source}")
    return data


def _excerpt(row: dict[str, Any]) -> str:
    """Group BSED performances by passage and other movement IDs by work."""
    for key in ("passage", "composition", "work"):
        value = row.get(key)
        if isinstance(value, str) and value:
            return value
    recording_id = row["id"]
    match = re.match(r"^(BSED-\d{2})_", recording_id)
    if match:
        return match.group(1)
    match = re.match(r"^(.*_Op\d+)-\d{2}_", recording_id)
    if match:
        return match.group(1)
    return recording_id


def _recordings(document: dict[str, Any], label: str) -> dict[str, dict[str, Any]]:
    rows = document.get("recordings")
    if not isinstance(rows, list) or not rows:
        raise ValueError(f"{label} must contain a non-empty recordings list")
    by_id: dict[str, dict[str, Any]] = {}
    splits = set()
    for row in rows:
        if (
            not isinstance(row, dict)
            or not isinstance(row.get("id"), str)
            or not row["id"]
        ):
            raise ValueError(f"{label} contains a recording without a valid id")
        recording_id = row["id"]
        if recording_id in by_id:
            raise ValueError(f"{label} contains duplicate recording id {recording_id}")
        split = row.get("split")
        if not isinstance(split, str) or not split:
            raise ValueError(f"{label} recording {recording_id} has no split")
        splits.add(split)
        by_id[recording_id] = row
    if len(splits) != 1:
        raise ValueError(f"{label} mixes incompatible splits: {sorted(splits)}")
    return by_id


def _xml(row: dict[str, Any], label: str) -> dict[str, Any]:
    try:
        scores = row["scores"]
        xml = scores["xml"]
    except (KeyError, TypeError) as exc:
        raise ValueError(
            f"{label} recording {row['id']} is missing scores.xml"
        ) from exc
    if not isinstance(xml, dict):
        raise TypeError(f"{label} recording {row['id']} scores.xml must be an object")
    return xml


def _numeric(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{label} must be numeric")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{label} must be finite")
    return number


def _paired(
    before: dict[str, Any], after: dict[str, Any]
) -> list[tuple[str, dict, dict]]:
    left = _recordings(before, "before")
    right = _recordings(after, "after")
    ids_left, ids_right = set(left), set(right)
    if ids_left != ids_right:
        missing_after = sorted(ids_left - ids_right)
        missing_before = sorted(ids_right - ids_left)
        raise ValueError(
            f"recording ids differ (missing after: {missing_after}; "
            f"missing before: {missing_before})"
        )
    paired = []
    for recording_id in sorted(ids_left):
        a, b = left[recording_id], right[recording_id]
        if a["split"] != b["split"]:
            raise ValueError(
                f"incompatible splits for {recording_id}: {a['split']} vs {b['split']}"
            )
        if _excerpt(a) != _excerpt(b):
            raise ValueError(f"inconsistent passage for {recording_id}")
        xml_a, xml_b = _xml(a, "before"), _xml(b, "after")
        ref_a = _numeric(
            xml_a.get("reference_count"), f"before {recording_id} reference_count"
        )
        ref_b = _numeric(
            xml_b.get("reference_count"), f"after {recording_id} reference_count"
        )
        if not math.isclose(ref_a, ref_b, rel_tol=0, abs_tol=1e-9):
            raise ValueError(
                f"inconsistent reference_count for {recording_id}: {ref_a:g} vs {ref_b:g}"
            )
        paired.append((recording_id, a, b))
    return paired


def _bootstrap_delta(
    diffs: np.ndarray,
    groups: list[str],
    *,
    samples: int,
    seed: int,
) -> tuple[float, float]:
    order, indices, counts = np.unique(groups, return_inverse=True, return_counts=True)
    sums = np.bincount(indices, weights=diffs)
    rng = np.random.default_rng(seed)
    picks = rng.integers(len(order), size=(samples, len(order)))
    denominators = counts[picks].sum(axis=1)
    means = sums[picks].sum(axis=1) / denominators
    low, high = np.percentile(means, [2.5, 97.5])
    return float(low), float(high)


def compare(
    before_source: str | Path | dict[str, Any],
    after_source: str | Path | dict[str, Any],
    *,
    samples: int = BOOTSTRAP_SAMPLES,
    seed: int = SEED,
) -> dict[str, Any]:
    """Return paired XML metric deltas and notation summaries.

    The percentile interval resamples whole excerpts/work groups, retaining all
    recordings in each sampled group. It is descriptive when the number of
    independent groups is small.
    """
    if type(samples) is not int or samples < 1:
        raise ValueError("bootstrap samples must be a positive integer")
    before, after = _read(before_source), _read(after_source)
    paired = _paired(before, after)
    xmls = [(_xml(a, "before"), _xml(b, "after")) for _, a, b in paired]
    metric_report = {}
    groups = [_excerpt(a) for _, a, _ in paired]
    for metric in METRICS:
        present = [metric in xa or metric in xb for xa, xb in xmls]
        if not any(present):
            continue
        if not all(metric in xa and metric in xb for xa, xb in xmls):
            raise ValueError(
                f"metric {metric} is missing from some paired scores.xml rows"
            )
        left = np.array(
            [
                _numeric(xa[metric], f"before {rid} {metric}")
                for (rid, _, _), (xa, _) in zip(paired, xmls, strict=True)
            ]
        )
        right = np.array(
            [
                _numeric(xb[metric], f"after {rid} {metric}")
                for (rid, _, _), (_, xb) in zip(paired, xmls, strict=True)
            ]
        )
        delta = right - left
        low, high = _bootstrap_delta(delta, groups, samples=samples, seed=seed)
        metric_report[metric] = {
            "before_macro_mean": float(left.mean()),
            "after_macro_mean": float(right.mean()),
            "delta_after_minus_before": float(delta.mean()),
            "improved": int(np.count_nonzero(delta > 1e-12)),
            "tied": int(np.count_nonzero(np.abs(delta) <= 1e-12)),
            "worse": int(np.count_nonzero(delta < -1e-12)),
            "paired_95_percentile_interval": [low, high],
        }

    notation = {}
    for side, index in (("before", 1), ("after", 2)):
        values = [row[index].get("scores", {}).get("notation") for row in paired]
        if any(not isinstance(value, dict) for value in values):
            raise ValueError(f"{side} is missing scores.notation in some recordings")
        summary = {}
        for key in NOTATION_SUMS:
            numbers = [
                _numeric(value.get(key), f"{side} notation {key} for {row[0]}")
                for row, value in zip(paired, values, strict=True)
            ]
            summary[key] = (
                int(sum(numbers))
                if all(x.is_integer() for x in numbers)
                else float(sum(numbers))
            )
        retained = [
            _numeric(value.get("retained"), f"{side} notation retained for {row[0]}")
            for row, value in zip(paired, values, strict=True)
        ]
        summary["minimum_retained"] = min(retained)
        notation[side] = summary

    return {
        "recordings": len(paired),
        "passages": len(set(groups)),
        "split": paired[0][1]["split"],
        "metrics": metric_report,
        "notation": notation,
        "bootstrap": {
            "samples": samples,
            "seed": seed,
            "grouping": "BSED passage; otherwise shared work/op number or recording id",
            "interpretation": "Descriptive percentile interval; small passage counts limit precision.",
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("before", help="baseline pipeline JSON")
    parser.add_argument("after", help="candidate pipeline JSON")
    parser.add_argument(
        "--json", dest="json_path", help="also write the report to this path"
    )
    args = parser.parse_args(argv)
    try:
        report = compare(args.before, args.after)
    except (TypeError, ValueError) as exc:
        parser.error(str(exc))
    rendered = json.dumps(report, indent=2, allow_nan=False) + "\n"
    if args.json_path:
        dest = Path(args.json_path)
        if dest.resolve() in {Path(args.before).resolve(), Path(args.after).resolve()}:
            parser.error("Choose a comparison output separate from the pipeline reports")
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(rendered, encoding="utf-8")
    sys.stdout.write(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
