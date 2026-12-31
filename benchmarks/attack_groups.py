"""Recall breakdown by pitch register and repeated versus fresh attacks."""

from collections import defaultdict

from benchmarks.boundaries import matched_attacks


def breakdown(notes, predicted, tolerance=0.05):
    """Return attack recall by pitch register and repeated versus fresh onset."""
    unique = {}
    for start, end, pitch in notes:
        key = (start, pitch)
        unique[key] = max(end, unique.get(key, end))

    refs = sorted((start, pitch) for start, pitch in unique)
    predicted = set(predicted)
    previous_end = defaultdict(lambda: float("-inf"))
    groups = {}
    for start, pitch in refs:
        groups[(start, pitch)] = (
            "repeat" if previous_end[pitch] >= start - 0.08000001 else "fresh"
        )
        previous_end[pitch] = max(previous_end[pitch], unique[(start, pitch)])

    # Make one global assignment so a single prediction cannot score in two
    # categories when nearby same-pitch onsets fall into different groups.
    matched = matched_attacks(refs, predicted, tolerance)

    categories = defaultdict(list)
    for at, pitch in refs:
        categories["bass" if pitch < 48 else "middle" if pitch < 72 else "high"].append(
            (at, pitch)
        )
        categories[groups[(at, pitch)]].append((at, pitch))

    result = {}
    for category, key in (
        ("bass", "bass_recall"),
        ("middle", "middle_recall"),
        ("high", "high_recall"),
        ("repeat", "repeat_recall"),
        ("fresh", "fresh_recall"),
    ):
        truth = categories[category]
        result[key] = (
            sum(note in matched for note in truth) / len(truth) if truth else 0.0
        )
    return result
