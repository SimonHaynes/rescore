"""Compare BSED note references with their cached sounding-pitch MusicXML.

The audit uses one annotation CSV per excerpt (performance suffix ``_1_``),
aligns on part, printed measure number, and measure-relative onset, and joins
MusicXML ties before comparing durations. Output contains aggregate counts and
timing summaries only, not note sequences.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from scipy.optimize import linear_sum_assignment

from benchmarks.written_metrics import read_reference


_PITCH_CLASS = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
_TOLERANCE_Q = 1 / 48
_OCTAVE_TRANSPOSING_SCORE_PARTS = {"contrabass", "contrabassoon"}


def _part_name(text):
    name = " ".join(str(text or "").lower().split())
    name = re.sub(r"^trombone\s+(alto|tenor|bass)$", r"\1 trombone", name)
    return name


def _integer_beats(text):
    try:
        return sum(int(x) for x in str(text).split("+"))
    except ValueError:
        return 4


def _measure_number(text):
    match = re.match(r"\s*(-?\d+)", str(text or ""))
    return int(match.group(1)) if match else None


def _midi(note):
    node = note.find("pitch")
    if node is None:
        return None
    step = node.findtext("step")
    if step not in _PITCH_CLASS:
        return None
    try:
        octave = int(node.findtext("octave"))
        alter = float(node.findtext("alter", "0"))
    except (TypeError, ValueError):
        return None
    midi = 12 * (octave + 1) + _PITCH_CLASS[step] + alter
    return int(round(midi)) if abs(midi - round(midi)) < 1e-8 else None


def _xml_score(path):
    """Return per-part score attacks with measure and quarter-note clocks."""
    root = ET.parse(path).getroot()
    diagnostics = Counter({"xml_repeat_markers": len(root.findall(".//repeat"))})
    part_names = {
        item.get("id"): item.findtext("part-name", "")
        for item in root.findall("part-list/score-part")
    }
    result = defaultdict(list)
    for part in root.findall("part"):
        name = _part_name(part_names.get(part.get("id"), ""))
        if not name:
            diagnostics["xml_parts_unnamed"] += 1
            continue
        divisions = 1
        beats, beat_type = 4, 4
        absolute_q = 0.0
        active_ties = {}
        for measure in part.findall("measure"):
            number = _measure_number(measure.get("number"))
            attrs = measure.find("attributes")
            if attrs is not None:
                if attrs.findtext("divisions"):
                    try:
                        divisions = int(attrs.findtext("divisions"))
                    except ValueError:
                        diagnostics["invalid_divisions"] += 1
                time = attrs.find("time")
                if time is not None:
                    beats = _integer_beats(time.findtext("beats", str(beats)))
                    try:
                        beat_type = int(time.findtext("beat-type", str(beat_type)))
                    except ValueError:
                        diagnostics["invalid_meter"] += 1
            capacity = beats * 4 / beat_type if beat_type else float(beats)
            cursor = 0
            current_staff = current_voice = None
            for child in measure:
                if child.tag == "backup":
                    cursor -= int(child.findtext("duration", "0")) / divisions
                    current_staff = current_voice = None
                    continue
                if child.tag == "forward":
                    cursor += int(child.findtext("duration", "0")) / divisions
                    continue
                if child.tag != "note":
                    continue
                try:
                    duration = int(child.findtext("duration", "0")) / divisions
                except ValueError:
                    diagnostics["invalid_note_duration"] += 1
                    continue
                chord = child.find("chord") is not None
                staff = child.findtext("staff", "1")
                voice = child.findtext("voice", "1")
                if not chord:
                    start_local = cursor
                    cursor += duration
                    current_staff, current_voice = staff, voice
                else:
                    start_local = cursor - duration
                    diagnostics["chord_tones"] += 1
                if child.find("rest") is not None:
                    continue
                pitch = _midi(child)
                if pitch is None:
                    diagnostics["unreadable_xml_pitch"] += 1
                    continue
                tie_types = {
                    node.get("type") for node in child.findall("tie")
                } | {
                    node.get("type") for node in child.findall("notations/tied")
                }
                event = {
                    "part": name,
                    "measure": number,
                    "local": start_local,
                    "absolute": absolute_q + start_local,
                    "duration": duration,
                    "pitch": pitch,
                }
                tie_key = (staff, voice, pitch)
                if "stop" in tie_types:
                    previous = active_ties.pop(tie_key, None)
                    if previous is None:
                        diagnostics["unmatched_tie_stops"] += 1
                    else:
                        event = dict(previous)
                        event["duration"] += duration
                if "start" in tie_types:
                    active_ties[tie_key] = event
                else:
                    result[name].append(event)
            absolute_q += capacity
        diagnostics["unterminated_ties"] += len(active_ties)
    return result, diagnostics


def _csv_rows(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream, delimiter=";"))


def _match_times(ref_events, xml_events, tolerance):
    """Monotone one-to-one onset matching for a single pitch and measure."""
    left = sorted(ref_events, key=lambda event: event["local"])
    right = sorted(xml_events, key=lambda event: event["local"])
    i = j = 0
    pairs = []
    while i < len(left) and j < len(right):
        delta = right[j]["local"] - left[i]["local"]
        if abs(delta) <= tolerance + 1e-10:
            pairs.append((left[i], right[j]))
            i += 1
            j += 1
        elif delta < 0:
            j += 1
        else:
            i += 1
    return pairs


def _onset_assignments(ref_events, xml_events, tolerance):
    """Maximize feasible onset pairs, then prefer equal pitches and low error."""
    if not ref_events or not xml_events:
        return []
    n_ref, n_xml = len(ref_events), len(xml_events)
    delta = np.abs(
        np.subtract.outer(
            [event["local"] for event in ref_events],
            [event["local"] for event in xml_events],
        )
    )
    valid = delta <= tolerance + 1e-10
    base = 2 * (n_ref + 1)
    pitch_equal = np.equal.outer(
        [event["pitch"] for event in ref_events],
        [event["pitch"] for event in xml_events],
    )
    weights = np.zeros((n_ref, n_xml + n_ref), dtype=float)
    weights[:, :n_xml] = np.where(
        valid, base + pitch_equal.astype(float) - delta / max(tolerance, 1e-9) * 1e-3,
        -base,
    )
    rows, cols = linear_sum_assignment(weights, maximize=True)
    return [
        (ref_events[i], xml_events[j])
        for i, j in zip(rows, cols)
        if j < n_xml and valid[i, j]
    ]


def _percent(count, total):
    return round(100 * count / total, 4) if total else None


def _median_abs(values):
    if not values:
        return None
    return round(float(np.median(np.abs(values))), 6)


def audit_excerpt(csv_path, xml_path):
    """Audit one excerpt and return JSON-safe aggregate evidence."""
    rows = _csv_rows(csv_path)
    normalized = read_reference(csv_path)
    # Keep source-row diagnostics aligned with the normalized event filter.
    selected = [
        row for row in rows
        if row["instrument"].strip() != "Timpani"
        and 24 <= int(row["pitch"]) <= 99
    ]
    if len(selected) != len(normalized):
        raise ValueError(f"reference filter mismatch for {csv_path}")

    xml_by_part, xml_diagnostics = _xml_score(xml_path)
    by_key = defaultdict(list)
    for notes in xml_by_part.values():
        for note in notes:
            by_key[(note["part"], note["measure"], note["pitch"])].append(note)

    refs = []
    repaired_duration = 0
    for row, event in zip(selected, normalized):
        start_measure = float(row["start_meas"])
        measure = math.floor(start_measure + 1e-9)
        fraction = start_measure - measure
        meter = row["time_sig"].split("/")
        try:
            capacity = int(meter[0]) * 4 / int(meter[1])
        except (ValueError, IndexError, ZeroDivisionError):
            capacity = 4.0
        local = fraction * capacity
        part = _part_name(row["part"])
        refs.append({
            "part": part,
            "measure": measure,
            "local": local,
            "quarter": event["quarter"],
            "duration": event["duration"],
            "source_duration": 4 * float(row["duration_quarter"]),
            "pitch": event["pitch"],
        })
        if abs(event["duration"] - 4 * float(row["duration_quarter"])) > 1e-9:
            repaired_duration += 1

    grouped_refs = defaultdict(list)
    for event in refs:
        grouped_refs[(event["part"], event["measure"], event["pitch"])].append(event)

    matches = []
    candidate_group_missing = Counter()
    ambiguous_groups = 0
    xml_candidate_count = 0
    for key, group in grouped_refs.items():
        candidates = by_key.get(key, [])
        xml_candidate_count += len(candidates)
        if not candidates:
            candidate_group_missing["part_measure_pitch_missing"] += len(group)
            continue
        if len(candidates) > 1 and any(
            abs(a["local"] - b["local"]) <= _TOLERANCE_Q
            for index, a in enumerate(candidates)
            for b in candidates[index + 1:]
        ):
            ambiguous_groups += 1
        matches.extend(_match_times(group, candidates, _TOLERANCE_Q))

    pitch_onset = len(matches)
    refs_by_part_measure = defaultdict(list)
    xml_by_part_measure = defaultdict(list)
    for event in refs:
        refs_by_part_measure[(event["part"], event["measure"])].append(event)
    for name, notes in xml_by_part.items():
        for note in notes:
            xml_by_part_measure[(name, note["measure"])].append(note)
    onset_pairs = []
    for key, group in refs_by_part_measure.items():
        onset_pairs.extend(
            _onset_assignments(group, xml_by_part_measure.get(key, []), _TOLERANCE_Q)
        )
    pitch_correct_onset = sum(ref["pitch"] == xml["pitch"] for ref, xml in onset_pairs)
    pitch_offsets = Counter(
        (ref["part"], xml["pitch"] - ref["pitch"])
        for ref, xml in onset_pairs
        if xml["pitch"] != ref["pitch"]
    )
    pitch_correct_with_octave_adjustment = sum(
        ref["pitch"] == xml["pitch"] - (
            12 if ref["part"] in _OCTAVE_TRANSPOSING_SCORE_PARTS else 0
        )
        for ref, xml in onset_pairs
    )
    duration_matches = sum(
        abs(ref["duration"] - xml["duration"]) <= _TOLERANCE_Q + 1e-10
        for ref, xml in matches
    )
    source_duration_matches = sum(
        abs(ref["source_duration"] - xml["duration"]) <= _TOLERANCE_Q + 1e-10
        for ref, xml in matches
    )
    normalized_duration_onset_matches = sum(
        abs(ref["duration"] - xml["duration"]) <= _TOLERANCE_Q + 1e-10
        for ref, xml in onset_pairs
    )
    source_duration_onset_matches = sum(
        abs(ref["source_duration"] - xml["duration"]) <= _TOLERANCE_Q + 1e-10
        for ref, xml in onset_pairs
    )
    onset_deltas = [xml["local"] - ref["local"] for ref, xml in matches]
    duration_deltas = [ref["duration"] - xml["duration"] for ref, xml in matches]
    source_duration_deltas = [
        ref["source_duration"] - xml["duration"] for ref, xml in matches
    ]
    quarter_offsets = [xml["absolute"] - ref["quarter"] for ref, xml in matches]
    quarter_offset = float(np.median(quarter_offsets)) if quarter_offsets else None
    quarter_offset_counts = Counter(
        round(round(offset / _TOLERANCE_Q) * _TOLERANCE_Q, 3)
        for offset in quarter_offsets
    )
    quarter_residuals = (
        [offset - quarter_offset for offset in quarter_offsets]
        if quarter_offset is not None else []
    )
    quarter_clock_matches = sum(
        abs(residual) <= _TOLERANCE_Q + 1e-10 for residual in quarter_residuals
    )
    quarter_groups = defaultdict(list)
    for ref, xml in matches:
        quarter_groups[ref["quarter"]].append(xml["absolute"])
    quarter_positions = sorted(
        (quarter, float(np.median(positions)))
        for quarter, positions in quarter_groups.items()
    )
    quarter_intervals = [
        (b[0] - a[0], b[1] - a[1])
        for a, b in zip(quarter_positions, quarter_positions[1:])
    ]
    quarter_interval_matches = sum(
        abs(ref_interval - xml_interval) <= _TOLERANCE_Q + 1e-10
        for ref_interval, xml_interval in quarter_intervals
    )
    return {
        "excerpt": Path(csv_path).name.split("_")[0],
        "csv": str(csv_path),
        "musicxml": str(xml_path),
        "reference_events": len(refs),
        "xml_attacks_in_reference_parts": sum(
            len(notes) for name, notes in xml_by_part.items()
            if name in {event["part"] for event in refs}
        ),
        "matched_pitch_onset": pitch_onset,
        "pitch_onset_recall_pct": _percent(pitch_onset, len(refs)),
        "measure_relative_onset_matches": len(onset_pairs),
        "measure_relative_onset_recall_pct": _percent(len(onset_pairs), len(refs)),
        "pitch_matches_given_measure_relative_onset": int(pitch_correct_onset),
        "pitch_accuracy_given_measure_relative_onset_pct": _percent(
            pitch_correct_onset, len(onset_pairs)
        ),
        "pitch_mismatches_at_measure_relative_onset": len(onset_pairs) - pitch_correct_onset,
        "pitch_accuracy_after_standard_bass_octave_adjustment_pct": _percent(
            pitch_correct_with_octave_adjustment, len(onset_pairs)
        ),
        "pitch_matches_after_standard_bass_octave_adjustment": int(
            pitch_correct_with_octave_adjustment
        ),
        "nonzero_pitch_offset_counts_by_part": {
            f"{part}:{offset:+d}": count
            for (part, offset), count in sorted(pitch_offsets.items())
        },
        "normalized_duration_matches": duration_matches,
        "normalized_duration_accuracy_pct": _percent(duration_matches, pitch_onset),
        "normalized_duration_matches_at_measure_relative_onset": normalized_duration_onset_matches,
        "normalized_duration_accuracy_given_measure_relative_onset_pct": _percent(
            normalized_duration_onset_matches, len(onset_pairs)
        ),
        "raw_duration_matches": source_duration_matches,
        "raw_duration_accuracy_pct": _percent(source_duration_matches, pitch_onset),
        "raw_duration_matches_at_measure_relative_onset": source_duration_onset_matches,
        "raw_duration_accuracy_given_measure_relative_onset_pct": _percent(
            source_duration_onset_matches, len(onset_pairs)
        ),
        "normalized_duration_repaired_events": repaired_duration,
        "normalized_duration_median_abs_error_quarters": _median_abs(duration_deltas),
        "raw_duration_median_abs_error_quarters": _median_abs(source_duration_deltas),
        "measure_relative_onset_median_abs_error_quarters": _median_abs(onset_deltas),
        "start_quarter_clock_offset_xml_minus_csv": (
            round(quarter_offset, 6) if quarter_offset is not None else None
        ),
        "start_quarter_clock_offset_cluster_count": len(quarter_offset_counts),
        "start_quarter_clock_offset_counts": {
            f"{offset:.3f}": count
            for offset, count in sorted(quarter_offset_counts.items())
        },
        "start_quarter_clock_residual_median_abs_quarters": _median_abs(quarter_residuals),
        "start_quarter_clock_matches_after_offset": quarter_clock_matches,
        "start_quarter_clock_match_pct": _percent(quarter_clock_matches, pitch_onset),
        "start_quarter_distinct_attack_intervals": len(quarter_intervals),
        "start_quarter_interval_matches": quarter_interval_matches,
        "start_quarter_interval_match_pct": _percent(
            quarter_interval_matches, len(quarter_intervals)
        ),
        "unmatched_reference_events": len(refs) - pitch_onset,
        "reference_events_without_measure_relative_onset_match": len(refs) - len(onset_pairs),
        "missing_part_measure_pitch_groups": candidate_group_missing["part_measure_pitch_missing"],
        "ambiguous_candidate_groups": ambiguous_groups,
        "xml_same_pitch_candidates_considered": xml_candidate_count,
        "xml_diagnostics": dict(sorted(xml_diagnostics.items())),
        "csv_start_measure_backjumps": sum(
            float(b["start_meas"]) < float(a["start_meas"]) - 1e-8
            for a, b in zip(selected, selected[1:])
        ),
    }


def audit_all(data_root=Path("data")):
    data_root = Path(data_root)
    reference_dir = data_root / "BSED_1.0/03_NoteAnnotations/Note-Level-Alignment"
    xml_dir = data_root / "BSED_1.0/01_ScoreData/MusicXML_sounding_pitch"
    csv_paths = sorted(reference_dir.glob("BSED-*_1_*.csv"))
    excerpts = []
    for csv_path in csv_paths:
        excerpt = csv_path.name.split("_")[0]
        xml_paths = sorted(xml_dir.glob(excerpt + "_*.musicxml"))
        if len(xml_paths) != 1:
            raise FileNotFoundError(f"Expected one XML for {excerpt}, found {len(xml_paths)}")
        excerpts.append(audit_excerpt(csv_path, xml_paths[0]))
    if len(excerpts) != 20:
        raise ValueError(f"Expected 20 distinct BSED excerpts, found {len(excerpts)}")

    totals = {
        "excerpts": len(excerpts),
        "reference_events": sum(x["reference_events"] for x in excerpts),
        "matched_pitch_onset": sum(x["matched_pitch_onset"] for x in excerpts),
        "measure_relative_onset_matches": sum(
            x["measure_relative_onset_matches"] for x in excerpts
        ),
        "pitch_matches_given_measure_relative_onset": sum(
            x["pitch_matches_given_measure_relative_onset"] for x in excerpts
        ),
        "pitch_matches_after_standard_bass_octave_adjustment": sum(
            x["pitch_matches_after_standard_bass_octave_adjustment"] for x in excerpts
        ),
        "normalized_duration_matches": sum(x["normalized_duration_matches"] for x in excerpts),
        "normalized_duration_matches_at_measure_relative_onset": sum(
            x["normalized_duration_matches_at_measure_relative_onset"] for x in excerpts
        ),
        "raw_duration_matches": sum(x["raw_duration_matches"] for x in excerpts),
        "raw_duration_matches_at_measure_relative_onset": sum(
            x["raw_duration_matches_at_measure_relative_onset"] for x in excerpts
        ),
        "normalized_duration_repaired_events": sum(x["normalized_duration_repaired_events"] for x in excerpts),
        "unmatched_reference_events": sum(x["unmatched_reference_events"] for x in excerpts),
    }
    totals["pitch_onset_recall_pct"] = _percent(
        totals["matched_pitch_onset"], totals["reference_events"]
    )
    totals["normalized_duration_accuracy_pct"] = _percent(
        totals["normalized_duration_matches"], totals["matched_pitch_onset"]
    )
    totals["raw_duration_accuracy_pct"] = _percent(
        totals["raw_duration_matches"], totals["matched_pitch_onset"]
    )
    totals["normalized_duration_accuracy_given_measure_relative_onset_pct"] = _percent(
        totals["normalized_duration_matches_at_measure_relative_onset"],
        totals["measure_relative_onset_matches"],
    )
    totals["raw_duration_accuracy_given_measure_relative_onset_pct"] = _percent(
        totals["raw_duration_matches_at_measure_relative_onset"],
        totals["measure_relative_onset_matches"],
    )
    totals["measure_relative_onset_recall_pct"] = _percent(
        totals["measure_relative_onset_matches"], totals["reference_events"]
    )
    totals["pitch_accuracy_given_measure_relative_onset_pct"] = _percent(
        totals["pitch_matches_given_measure_relative_onset"],
        totals["measure_relative_onset_matches"],
    )
    totals["pitch_accuracy_after_standard_bass_octave_adjustment_pct"] = _percent(
        totals["pitch_matches_after_standard_bass_octave_adjustment"],
        totals["measure_relative_onset_matches"],
    )
    totals["start_quarter_interval_matches"] = sum(
        x["start_quarter_interval_matches"] for x in excerpts
    )
    totals["start_quarter_distinct_attack_intervals"] = sum(
        x["start_quarter_distinct_attack_intervals"] for x in excerpts
    )
    totals["start_quarter_interval_match_pct"] = _percent(
        totals["start_quarter_interval_matches"],
        totals["start_quarter_distinct_attack_intervals"],
    )
    pitch_offset_counts = Counter()
    for item in excerpts:
        pitch_offset_counts.update(item["nonzero_pitch_offset_counts_by_part"])
    totals["nonzero_pitch_offset_counts_by_part"] = dict(sorted(pitch_offset_counts.items()))
    offsets = [
        x["start_quarter_clock_offset_xml_minus_csv"]
        for x in excerpts if x["start_quarter_clock_offset_xml_minus_csv"] is not None
    ]
    totals["start_quarter_offset_range_quarters"] = (
        [round(min(offsets), 6), round(max(offsets), 6)] if offsets else None
    )
    xml_diagnostics = Counter()
    for item in excerpts:
        xml_diagnostics.update(item["xml_diagnostics"])
    totals["xml_diagnostics"] = dict(sorted(xml_diagnostics.items()))
    return {"version": 1, "method": {
        "csv_choice": "BSED performance suffix _1_: one CSV per 20 excerpts",
        "event_alignment": "part name + numbered score measure + measure-relative onset + exact MIDI pitch",
        "onset_tolerance_quarters": _TOLERANCE_Q,
        "duration_tolerance_quarters": _TOLERANCE_Q,
        "musicxml_ties": "joined before matching; sounding-pitch files used directly",
        "pitch_comparison": "strict MIDI pitch plus diagnostic -12 XML adjustment for contrabass/contrabassoon octave-transposing notation",
        "start_quarter_clock": "compared with XML absolute quarter clock after one robust excerpt-level constant offset",
        "duration_comparison": "normalized read_reference duration and uncorrected source duration_quarter × 4",
    }, "totals": totals, "excerpts": excerpts}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, default=Path("output/written/reference-audit.json"))
    args = parser.parse_args()
    result = audit_all(args.data_root)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(result["totals"], indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
