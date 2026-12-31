"""Small playability diagnostics for written-score JSON drafts.

Run with one or more score files or directories. Directory inputs are scanned
recursively; only full-score JSON objects are included.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from itertools import pairwise
from pathlib import Path

from rescore.score.registers import ORCHESTRA

_INSTRUMENTS = {value[0]: value for value in ORCHESTRA.values()}
_WIND_FAMILIES = {"woodwind", "brass"}


def measure(score: dict) -> dict[str, int]:
    """Return flat integer counts describing likely part-level playability issues.

    ``wind_excess_ticks`` is measured in each score's raw divisions, so values
    from scores with different divisions are not directly comparable.
    """
    parts = score.get("parts", [])
    if not isinstance(parts, list):
        parts = []
    quarter = score.get("divisions", 48)
    if type(quarter) is not int or quarter <= 0:
        quarter = 48

    result = {
        "parts": len(parts),
        "notes": 0,
        "wind_parts": 0,
        "wind_polyphonic_parts": 0,
        "wind_excess_ticks": 0,
        "wind_peak": 0,
        "string_chords_over_two": 0,
        "short_gap_leaps": 0,
        "wind_short_gap_leaps": 0,
        "string_short_gap_leaps": 0,
        "duplicate_events": 0,
        "wind_or_brass_outside_register": 0,
        "single_note_wind_parts": 0,
        "monophonic_wind_parts": 0,
    }

    for part in parts:
        if not isinstance(part, dict):
            continue
        instrument = _INSTRUMENTS.get(part.get("program"))
        family = instrument[3] if instrument else None
        lines = part.get("lines", [])
        if not isinstance(lines, list):
            continue

        events: list[tuple[int, int, int, int]] = []
        line_events: list[list[tuple[int, int, int]]] = []
        for line_index, line in enumerate(lines):
            if not isinstance(line, list):
                continue
            clean = []
            for event in line:
                if (
                    not isinstance(event, (tuple, list))
                    or len(event) != 3
                    or any(type(value) is not int for value in event)
                ):
                    continue
                onset, duration, pitch = event
                if duration <= 0 or not 0 <= pitch <= 127:
                    continue
                clean.append((onset, duration, pitch))
                events.append((onset, duration, pitch, line_index))
            clean.sort()
            line_events.append(clean)

        result["notes"] += len(events)
        occurrences = Counter(
            (onset, duration, pitch) for onset, duration, pitch, _ in events
        )
        result["duplicate_events"] += sum(
            count - 1 for count in occurrences.values() if count > 1
        )

        is_unpitched_part = (
            bool(part.get("unpitched"))
            or part.get("pitched") is False
            or bool(part.get("is_unpitched"))
            or part.get("program") in range(112, 120)
            or any(
                word in str(part.get("name", "")).casefold()
                for word in ("percussion", "cymbal", "drum", "gong", "triangle")
            )
        )
        if family == "strings" and not is_unpitched_part:
            pitches_at_onset: dict[int, set[int]] = defaultdict(set)
            for onset, _, pitch, _ in events:
                pitches_at_onset[onset].add(pitch)
            result["string_chords_over_two"] += sum(
                len(pitches) > 2 for pitches in pitches_at_onset.values()
            )

        if not is_unpitched_part:
            for clean in line_events:
                by_event: dict[tuple[int, int], list[int]] = defaultdict(list)
                for onset, duration, pitch in clean:
                    by_event[(onset, onset + duration)].append(pitch)
                groups = sorted(
                    (onset, end, pitches) for (onset, end), pitches in by_event.items()
                )
                for left, right in pairwise(groups):
                    if len(left[2]) != 1 or len(right[2]) != 1:
                        continue
                    gap = right[0] - left[1]
                    if 0 <= gap < quarter and abs(right[2][0] - left[2][0]) > 12:
                        result["short_gap_leaps"] += 1
                        if family in _WIND_FAMILIES:
                            result["wind_short_gap_leaps"] += 1
                        elif family == "strings":
                            result["string_short_gap_leaps"] += 1

        if family not in _WIND_FAMILIES:
            continue
        result["wind_parts"] += 1
        low, high = instrument[1:3]
        if not is_unpitched_part:
            result["wind_or_brass_outside_register"] += sum(
                not low <= pitch <= high for _, _, pitch, _ in events
            )

        # Sweep pitch counts by part. Integrating the excess over each interval
        # yields ticks, and processing ends before starts permits adjacent notes.
        changes: dict[int, Counter[int]] = defaultdict(Counter)
        if not is_unpitched_part:
            for onset, duration, pitch, _ in events:
                changes[onset][pitch] += 1
                changes[onset + duration][pitch] -= 1
        active: Counter[int] = Counter()
        previous = None
        peak = 0
        excess_ticks = 0
        for tick in sorted(changes):
            if previous is not None:
                distinct = sum(count > 0 for count in active.values())
                excess_ticks += max(0, distinct - 1) * (tick - previous)
            active.update(changes[tick])
            peak = max(peak, sum(count > 0 for count in active.values()))
            previous = tick
        result["wind_peak"] = max(result["wind_peak"], peak)
        result["wind_excess_ticks"] += excess_ticks
        if peak > 1:
            result["wind_polyphonic_parts"] += 1
        if not is_unpitched_part and len(events) == 1:
            result["single_note_wind_parts"] += 1
        if not is_unpitched_part and len(events) > 0 and peak <= 1:
            result["monophonic_wind_parts"] += 1

    return result


def _is_full_score(path: Path) -> bool:
    try:
        with path.open(encoding="utf-8") as stream:
            data = json.load(stream)
    except (OSError, UnicodeError, json.JSONDecodeError):
        return False
    return (
        isinstance(data, dict)
        and isinstance(data.get("parts"), list)
        and type(data.get("bars")) is int
        and type(data.get("divisions")) is int
        and type(data.get("beats")) is int
    )


def _input_files(inputs: list[str]) -> list[Path]:
    candidates: set[Path] = set()
    for item in inputs:
        path = Path(item)
        if path.is_dir():
            candidates.update(candidate.resolve() for candidate in path.rglob("*.json"))
        elif path.is_file() and path.suffix.lower() == ".json":
            candidates.add(path.resolve())
    excluded = (".evidence.json", ".metrics.json", ".log.json")
    return sorted(
        path
        for path in candidates
        if (
            not path.name.lower().endswith(excluded)
            and not any(
                part.casefold() in {"evidence", "metrics", "logs"}
                for part in path.parts
            )
            and _is_full_score(path)
        )
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="+", help="score JSON files or directories")
    args = parser.parse_args(argv)
    files = _input_files(args.paths)
    if not files:
        parser.error("no full-score JSON files found")
    totals = {key: 0 for key in measure({"parts": []})}
    per_file = []
    for path in files:
        with path.open(encoding="utf-8") as stream:
            counts = measure(json.load(stream))
        per_file.append({"file": str(path), **counts})
        for key, count in counts.items():
            if key == "wind_peak":
                totals[key] = max(totals[key], count)
            else:
                totals[key] += count
    print(json.dumps({"totals": totals, "files": per_file}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
