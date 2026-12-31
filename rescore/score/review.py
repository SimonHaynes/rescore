"""Sanity checks for concert-pitch list-of-parts scores."""

from bisect import bisect_right
from collections import Counter
from math import isfinite

from .notation import part_names
from .registers import ORCHESTRA


def review(score):
    errors, warnings, stats = [], [], {}
    if not isinstance(score, dict):
        return {"errors": ["Expected a score object"], "warnings": [], "parts": {}}

    div = score.get("divisions", 12)
    beats = score.get("beats")
    beat_type = score.get("beat_type", 4)
    bars = score.get("bars")
    if type(div) is not int or div not in (12, 48):
        errors.append("Divisions must be 12 or 48")
        div = 12
    valid_meter = (
        type(beats) is int and beats > 0
        and type(beat_type) is int and beat_type in (2, 4, 8)
    )
    if not valid_meter:
        errors.append("Invalid meter")
        beats, beat_type = 4, 4
    valid_bars = type(bars) is int and bars > 0
    if not valid_bars:
        errors.append("Invalid measure count")
        bars = 1
    ticks_per_beat = div * 4 // beat_type
    bar_ticks = beats * ticks_per_beat
    total = bar_ticks * bars
    pickup = score.get("pickup_ticks", 0)
    if pickup is None:
        pickup = 0
    if type(pickup) is not int or pickup < 0:
        errors.append("Invalid pickup")
        pickup = 0
    if pickup >= bar_ticks:
        errors.append("Invalid pickup length")
        pickup = 0

    bpm = score.get("bpm", 120)
    if type(bpm) not in (int, float) or not isfinite(bpm) or bpm <= 0:
        errors.append("Invalid tempo")
        bpm = 120

    durations = score.get("beat_durations")
    if durations is not None:
        invalid_durations = (
            not isinstance(durations, list)
            or len(durations) != bars * beats
            or any(
                type(x) not in (int, float) or not isfinite(x) or x <= 0
                for x in durations
            )
        )
        if invalid_durations:
            errors.append("Expected one positive duration per beat")
            durations = None
    duration_prefix = [0.0]
    if durations:
        for duration in durations:
            duration_prefix.append(duration_prefix[-1] + duration)

    marks = score.get("tempo_marks")
    parsed_marks = []
    if marks is not None:
        if not isinstance(marks, list):
            errors.append("Invalid tempo marks")
            marks = []
        for item in marks:
            try:
                bar, rate = item
                if (
                    type(bar) is not int or not 0 <= bar < bars
                    or type(rate) not in (int, float) or not isfinite(rate) or rate <= 0
                ):
                    raise ValueError
                parsed_marks.append((bar, float(rate)))
            except (TypeError, ValueError):
                errors.append("Invalid tempo mark")
    parsed_marks.sort()
    if parsed_marks and parsed_marks[0][0] != 0:
        parsed_marks.insert(0, (0, float(bpm)))

    bar_prefix = [0.0]
    if parsed_marks:
        rates = []
        mark_bars = [bar for bar, _ in parsed_marks]
        for bar in range(bars):
            rates.append(parsed_marks[max(0, bisect_right(mark_bars, bar) - 1)][1])
        for rate in rates:
            bar_prefix.append(bar_prefix[-1] + bar_ticks * 60 / (div * rate))

    def elapsed(a, b):
        if b <= a:
            return 0.0
        if durations:
            def at(tick):
                if tick >= len(durations) * ticks_per_beat:
                    return duration_prefix[-1]
                beat, remainder = divmod(tick, ticks_per_beat)
                return duration_prefix[beat] + durations[beat] * remainder / ticks_per_beat
            return at(b) - at(a)
        if parsed_marks:
            def at(tick):
                bar, remainder = divmod(tick, bar_ticks)
                bar = min(bar, bars)
                if bar == bars:
                    return bar_prefix[-1]
                rate_index = max(0, bisect_right(mark_bars, bar) - 1)
                rate = parsed_marks[rate_index][1]
                return bar_prefix[bar] + remainder * 60 / (div * rate)
            return at(b) - at(a)
        return (b - a) * 60 / (div * float(bpm))

    parts = score.get("parts")
    if not isinstance(parts, list):
        return {"errors": errors + ["Expected parts list"], "warnings": warnings, "parts": stats}

    def printed_bar(t):
        n = t // bar_ticks
        return n if pickup else n + 1

    for part, name in zip(parts, part_names(parts), strict=True):
        if not isinstance(part, dict):
            errors.append("Malformed part")
            continue
        lname = name.casefold()
        percussion = (
            any(word in lname for word in ("percussion", "timpani", "cymbal", "drum", "gong", "triangle"))
            or part.get("program") in range(112, 120)
        )
        lines = part.get("lines", [])
        if not isinstance(lines, list):
            errors.append(f"{name} malformed lines")
            continue
        events = []
        line_events = []
        for vi, line in enumerate(lines):
            if not isinstance(line, list):
                errors.append(f"{name} malformed voice")
                continue
            clean = []
            for event in line:
                try:
                    t, d, pitch = event
                except (TypeError, ValueError):
                    errors.append(f"{name} malformed note")
                    continue
                if any(type(x) is not int for x in (t, d, pitch)):
                    errors.append(f"{name} expected integer note values")
                    continue
                minimum = bar_ticks - pickup if pickup else 0
                if t < minimum or d <= 0 or t + d > total or not 0 <= pitch <= 127:
                    errors.append(f"{name} invalid span or MIDI pitch at bar {printed_bar(max(0,t))}")
                    continue
                clean.append((t, d, pitch, vi))
            clean.sort()
            for i, a in enumerate(clean):
                for b in clean[i + 1:]:
                    if b[0] >= a[0] + a[1]:
                        break
                    if (a[0], a[1]) != (b[0], b[1]):
                        errors.append(f"{name} overlapping notes in voice {vi + 1} at bar {printed_bar(b[0])}")
                        break
            line_events.append(clean)
            events.extend(clean)

        duplicate_count = 0
        seen = set()
        first_duplicate = None
        for t, d, p, _ in events:
            k = (t, d, p)
            if k in seen:
                duplicate_count += 1
                first_duplicate = first_duplicate or t
            seen.add(k)
        if duplicate_count:
            errors.append(f"{name} has {duplicate_count} duplicate note(s), first at bar {printed_bar(first_duplicate)}")

        pitches = {e[2] for e in events}
        intervals = sorted((e[0], e[0] + e[1]) for e in events)
        union = []
        for a, b in intervals:
            if union and a <= union[-1][1]:
                union[-1] = (union[-1][0], max(union[-1][1], b))
            else:
                union.append((a, b))
        scored_length = total - (bar_ticks - pickup if pickup else 0)
        activity = sum(b - a for a, b in union) / scored_length if scored_length else 0.0
        max_simul = 0
        sweep = {}
        for t, d, p, _ in events:
            sweep.setdefault(t, Counter())[p] += 1
            sweep.setdefault(t+d, Counter())[p] -= 1
        active = Counter()
        for t in sorted(sweep):
            active.update(sweep[t])
            max_simul = max(max_simul, sum(v > 0 for v in active.values()))

        short_largest = 0
        large_first = None
        large_count = 0
        for voice in line_events:
            grouped = []
            for t, d, p, _ in voice:
                if grouped and (grouped[-1][0], grouped[-1][1]) == (t, d):
                    grouped[-1][2].append(p)
                else:
                    grouped.append([t,d,[p]])
            for left, right in zip(grouped, grouped[1:]):
                gap = right[0] - (left[0] + left[1])
                if gap < 0 or len(left[2]) != 1 or len(right[2]) != 1:
                    continue
                leap = abs(right[2][0] - left[2][0])
                if gap < div:
                    short_largest = max(short_largest, leap)
                if gap < div and leap > 12:
                    if large_first is None or right[0] < large_first[0]:
                        large_first = (right[0], leap)
                    large_count += 1
        if large_first and not percussion:
            warnings.append(
                f"{name} has {large_count} large connected leap(s), first {large_first[1]} "
                f"semitones at bar {printed_bar(large_first[0])}"
            )

        raw_breaths = part.get("breaths", [])
        breaths = (
            {x for x in raw_breaths if type(x) is int}
            if isinstance(raw_breaths, list) else set()
        )
        breaks = {((b + 1) * bar_ticks if pickup else b * bar_ticks) for b in breaths}
        longest = 0.0
        blocks = []
        for a, b in intervals:
            if (
                blocks and a - blocks[-1][1] < max(1, div // 2)
                and not any(blocks[-1][1] <= x <= a for x in breaks)
            ):
                blocks[-1] = (blocks[-1][0], max(blocks[-1][1], b))
            else:
                blocks.append((a, b))
        for a, b in blocks:
            cuts = sorted(x for x in breaks if a < x < b)
            edges = [a] + cuts + [b]
            longest = max(longest, *(elapsed(x, y) for x, y in zip(edges, edges[1:])))
        stats[name] = {
            "notes": len(events),
            "unique_pitches": len(pitches),
            "range": [min(pitches), max(pitches)] if pitches else [],
            "activity_fraction": round(activity, 4),
            "max_short_gap_leap": short_largest,
            "longest_unbroken_seconds": round(longest, 2),
            "maximum_simultaneous_pitches": max_simul,
        }

        program = part.get("program")
        instrument = next((v for v in ORCHESTRA.values() if v[0] == program), None)
        if instrument and instrument[3] in ("woodwind", "brass"):
            low, high = instrument[1:3]
            if max_simul > 1:
                warnings.append(
                    f"{name} is polyphonic (maximum {max_simul} simultaneous pitches)"
                )
            if longest > 18:
                warnings.append(f"{name} plays continuously for {longest:.1f}s without a break")
            outside = [e for e in events if not low <= e[2] <= high]
            if outside:
                warnings.append(
                    f"{name} has {len(outside)} note(s) outside sounding register {low}–{high}, "
                    f"first bar {printed_bar(outside[0][0])}"
                )
        if instrument and instrument[3] == "strings":
            chord_sizes = Counter(e[0] for e in events)
            bad = [(t,n) for t,n in chord_sizes.items() if n > 2]
            instruction_text = str(part.get("instructions", "")).casefold()
            has_division = "divisi" in instruction_text or "div." in instruction_text or bool(part.get("division"))
            if bad and not has_division:
                t,n = min(bad)
                warnings.append(
                    f"{name} has {len(bad)} string chord(s) over two notes, "
                    f"first {n} notes at bar {printed_bar(t)}"
                )
    return {"errors": errors, "warnings": warnings, "parts": stats}
