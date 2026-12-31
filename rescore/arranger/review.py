"""Independent checks and octave editing for a concert-pitch score."""

from copy import deepcopy
from itertools import accumulate, groupby
from math import isfinite

from .instruments import ENSEMBLES, LEVELS, PARTS
from ..score.sheet import DIV

LEAP = {"advanced": 12, "intermediate": 9, "beginner": 7}


def attacks(part):
    """Group simultaneous notes of one hand."""
    for t, group in groupby(part["notes"], key=lambda e: e[0]):
        yield t, list(group)


def review(score):
    errors, warnings, stats = [], [], {}
    length = score["meter"] * DIV
    level = score["ability"]
    step = LEVELS[level]
    if set(score["parts"]) != set(ENSEMBLES[score["ensemble"]]):
        errors.append("Unexpected instrumentation")
    if (
        score["bars"] < 1
        or score["meter"] not in (2, 3, 4)
        or not 20 <= score["bpm"] <= 300
    ):
        errors.append("Invalid measure count, meter or tempo")
    beat_times = score.get("beat_durations", [])
    if not isinstance(beat_times, list) or (
        beat_times
        and (
            len(beat_times) != score["meter"] * score["bars"]
            or any(
                type(d) not in (int, float) or not isfinite(d) or d <= 0
                for d in beat_times
            )
        )
    ):
        errors.append("Expected one positive duration per beat")
        beat_times = []
    clock = list(
        accumulate((d / DIV for d in beat_times for _ in range(DIV)), initial=0.0)
    )

    def elapsed(start, stop):
        if 0 <= start <= stop < len(clock) and type(start) is int and type(stop) is int:
            return clock[stop] - clock[start]
        return (stop - start) * 60 / (DIV * max(1, score["bpm"]))

    if not -7 <= score["fifths"] <= 7 or score["mode"] not in ("major", "minor"):
        errors.append("Invalid key")
    for change in score.get("changes", []):
        if (
            not 1 < change["bar"] <= score["bars"]
            or not -7 <= change["fifths"] <= 7
            or change["mode"] not in ("major", "minor")
        ):
            errors.append("Invalid key change")
    for key, part in score["parts"].items():
        for t, mark in part["marks"]:
            if (
                t % length
                or not 0 <= t < length * score["bars"]
                or mark not in ("p", "mp", "mf", "f")
            ):
                errors.append(f"{key} invalid dynamic marking")
        player = PARTS[key]
        low, high = player.limits(level)
        end, prev, since = -1, None, 0
        pitches = set()
        durations = set()
        largest = 0
        count = 0
        longest = 0
        for t, group in attacks(part):
            count += 1
            location = f"{key} bar {t // length + 1}"
            d = group[0][1]
            chord = [e[2] for e in group]
            if any(type(n) != int for event in group for n in event):
                errors.append(f"{location} expected integer times and pitches")
            if (
                t < 0
                or t < end
                or d <= 0
                or t + d > length * score["bars"]
                or t % step
                or d % step
            ):
                errors.append(f"{location} overlap, timing or subdivision")
            if min(chord) < low or max(chord) > high:
                errors.append(f"{location} outside {low}–{high}")
            if len(group) > 1 and (
                key not in ("rh", "lh")
                or len(set(chord)) != len(group)
                or any(e[1] != d for e in group)
                or max(chord) - min(chord) > 12
                or len(chord) > 5
            ):
                errors.append(f"{location} unplayable chord")
            if t > end:
                since = t
            longest = max(longest, elapsed(since, t + d))
            if prev is not None and t - end < 4:
                leap = abs(max(chord) - prev)
                largest = max(largest, leap)
                if leap > LEAP[level]:
                    warnings.append(f"{location} leap of {leap} semitones")
            prev, end = max(chord), t + d
            pitches.update(chord)
            durations.add(d)
        seconds = round(longest, 1)
        if seconds > 11 and player.breath:
            warnings.append(f"{key} plays for {seconds}s without a break")
        if count == 0 or (len(pitches) < 3 and score["bars"] >= 8):
            warnings.append(f"{key} little pitch movement")
        stats[key] = {
            "attacks": count,
            "distinct_pitches": len(pitches),
            "durations": sorted(durations),
            "largest_leap": largest,
            "longest_run_seconds": seconds,
            "range": [min(pitches), max(pitches)] if pitches else [],
        }
    if not any(p["notes"] for p in score["parts"].values()):
        errors.append("Empty score")
    return {"errors": errors, "warnings": warnings, "parts": stats}


def revise(score):
    """Minimize excessive leaps, changing as few octaves as possible, including hand chords."""
    result = deepcopy(score)
    level = score["ability"]
    for key, part in result["parts"].items():
        low, high = PARTS[key].limits(level)
        groups = list(attacks(part))
        costs = {None: 0}
        back = []
        end = -1
        for t, group in groups:
            pitches = [n[2] for n in group]
            choices = [
                offset
                for offset in range(-120, 121, 12)
                if low <= min(pitches) + offset and max(pitches) + offset <= high
            ]
            if not choices:
                raise ValueError(f"No playable octave for {key} at tick {t}")
            links, new = {}, {}
            for offset in choices:
                q = max(pitches) + offset

                def penalty(p, q=q, gap=t - end):
                    if p is None or gap >= 4:
                        return 0
                    return max(0, abs(p - q) - LEAP[level]) ** 2

                cost, p = min((s + penalty(p), p) for p, s in costs.items())
                new[q] = cost + 0.025 * abs(offset)
                links[q] = p
            back.append(links)
            costs = new
            end = t + group[0][1]
        q = min(costs, key=costs.get)
        for (_, group), link in zip(reversed(groups), reversed(back)):
            delta = q - max(n[2] for n in group)
            for n in group:
                n[2] += delta
            q = link[q]
    return result
