"""Part and instrument attribution metrics for written-score transcription.

Events use ``start`` seconds, integer MIDI ``pitch``, and ``part`` and
``instrument`` labels. All F1 values are percentages. Event matches are
one-to-one and require the same pitch and an onset within the given tolerance.
"""

from __future__ import annotations

import re
from collections import defaultdict
from functools import lru_cache

import numpy as np
from scipy.optimize import linear_sum_assignment


_STRINGS = (
    "violin", "viola", "cello", "violoncello", "contrabass", "double bass",
    "string ensemble", "slow strings", "synth strings", "harp",
)
_WOODWIND = (
    "flute", "piccolo", "oboe", "english horn", "cor anglais", "clarinet",
    "saxophone", "bassoon", "contrabassoon", "recorder", "pan flute",
    "shakuhachi", "whistle", "ocarina",
)
_BRASS = (
    "french horn", "horn", "trumpet", "trombone", "tuba", "cornet",
    "flugelhorn", "brass section", "muted trumpet", "synth brass",
)
_PERCUSSION = (
    "timpani", "percussion", "drum", "glockenspiel", "vibraphone", "marimba",
    "xylophone", "tubular bells", "steel drums", "woodblock", "taiko",
)
_FAMILY_ALIASES = {
    "strings": _STRINGS,
    "woodwind": _WOODWIND,
    "brass": _BRASS,
    "percussion": _PERCUSSION,
}
_VOICE_SUFFIX = re.compile(
    r"(?:[\s_-]+(?:\d+|[ivxlcdm]+|first|second|third|fourth|fifth|sixth)|\d+)$",
    re.IGNORECASE,
)


def _clean(value):
    if value is None:
        return ""
    text = str(value).strip().lower()
    text = re.sub(r"[._]+", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text


@lru_cache(maxsize=256)
def _normal_instrument(value):
    """Canonicalize common aliases and remove a trailing player number."""
    name = _clean(value)
    name = re.sub(r"^(?:\d+(?:st|nd|rd|th)?|first|second|third|fourth|fifth|sixth)[\s_-]+", "", name)
    while _VOICE_SUFFIX.search(name):
        name = _VOICE_SUFFIX.sub("", name).strip()
    aliases = {
        "violoncello": "cello",
        "cello": "cello",
        "double bass": "contrabass",
        "bass viol": "contrabass",
        "french horn": "horn",
        "cor anglais": "english horn",
        "contra bassoon": "contrabassoon",
        "contrabassoon": "contrabassoon",
        "alto trombone": "trombone",
        "tenor trombone": "trombone",
        "bass trombone": "trombone",
        "bass clarinet": "clarinet",
    }
    return aliases.get(name, name)


@lru_cache(maxsize=256)
def family(instrument):
    """Map a CSV or common instrument/program name to its orchestra family.

    Matching ignores case, surrounding whitespace, and trailing player
    numbers/ordinals. Unrecognized names, including keyboard instruments, map
    to ``"other"``.
    """
    name = _normal_instrument(instrument)
    for label, names in _FAMILY_ALIASES.items():
        if any(name == _normal_instrument(item) for item in names):
            return label
    return "other"


def _events(data):
    if data is None:
        return []
    if isinstance(data, dict):
        if "events" in data:
            return list(data["events"])
        if "notes" in data:
            return list(data["notes"])
    return list(data)


def _label(event, key):
    value = event.get(key)
    return _clean(value) or None


def _group_matches(reference, estimates, key, tolerance):
    """Count maximum one-to-one same-key attacks with a sorted sweep."""
    left = defaultdict(list)
    right = defaultdict(list)
    for event in reference:
        left[key(event)].append(float(event["start"]))
    for event in estimates:
        right[key(event)].append(float(event["start"]))

    hits = 0
    for label, ref_times in left.items():
        est_times = right.get(label, ())
        if not est_times:
            continue
        hits += _match_times(sorted(ref_times), sorted(est_times), tolerance)
    return hits


def _match_times(ref_times, est_times, tolerance):
    """Count one-to-one matches for two sorted onset lists."""
    i = j = hits = 0
    while i < len(ref_times) and j < len(est_times):
        delta = est_times[j] - ref_times[i]
        if abs(delta) <= tolerance + 1e-12:
            hits += 1
            i += 1
            j += 1
        elif delta < 0:
            j += 1
        else:
            i += 1
    return hits


def _pitch_times(events):
    result = defaultdict(list)
    for event in events:
        result[event["pitch"]].append(float(event["start"]))
    return {pitch: sorted(times) for pitch, times in result.items()}


def _score(hits, n_ref, n_est):
    return 200.0 * hits / max(1, n_ref + n_est)


def _part_key(event, index, side):
    value = _label(event, "part")
    if value:
        return value
    # Missing labels on one side form one anonymous track. They still take
    # part in the best-part assignment without inventing a track per note.
    return f"__anonymous_{side}__"


def part_metrics(reference, estimates, tolerance=0.05):
    """Return family, instrument, and best-assigned part onset F1 percentages.

    ``family_f1`` matches pitch/onsets within one of strings, woodwind, brass,
    percussion, or other. ``instrument_f1`` uses canonical instrument types,
    so player numbers such as Violin 1/2 are interchangeable. ``part_f1``
    builds pitch/onset hit counts for every reference/estimate part pair, then
    uses a one-to-one Hungarian assignment that maximizes total hits. Part
    names do not need to agree. All denominators include every supplied event.
    """
    if tolerance < 0:
        raise ValueError("tolerance must be non-negative")
    ref = _events(reference)
    est = _events(estimates)
    family_hits = _group_matches(
        ref,
        est,
        lambda event: (event["pitch"], family(event.get("instrument"))),
        tolerance,
    )
    instrument_hits = _group_matches(
        ref,
        est,
        lambda event: (event["pitch"], _normal_instrument(event.get("instrument"))),
        tolerance,
    )

    ref_parts = defaultdict(list)
    est_parts = defaultdict(list)
    for index, event in enumerate(ref):
        ref_parts[_part_key(event, index, "ref")].append(event)
    for index, event in enumerate(est):
        est_parts[_part_key(event, index, "est")].append(event)

    ref_groups = list(ref_parts.values())
    est_groups = list(est_parts.values())
    ref_pitch_times = [_pitch_times(events) for events in ref_groups]
    est_pitch_times = [_pitch_times(events) for events in est_groups]
    part_hits = 0
    if ref_groups and est_groups:
        weights = np.zeros((len(ref_groups), len(est_groups)), dtype=np.int64)
        for i, ref_histogram in enumerate(ref_pitch_times):
            for j, est_histogram in enumerate(est_pitch_times):
                weights[i, j] = sum(
                    _match_times(ref_histogram[pitch], est_histogram[pitch], tolerance)
                    for pitch in ref_histogram.keys() & est_histogram.keys()
                )
        rows, cols = linear_sum_assignment(weights, maximize=True)
        part_hits = int(weights[rows, cols].sum())

    total_ref, total_est = len(ref), len(est)
    return {
        "reference_count": total_ref,
        "estimate_count": total_est,
        "family_match_count": family_hits,
        "instrument_match_count": instrument_hits,
        "part_match_count": part_hits,
        "family_f1": _score(family_hits, total_ref, total_est),
        "instrument_f1": _score(instrument_hits, total_ref, total_est),
        "part_f1": _score(part_hits, total_ref, total_est),
    }
