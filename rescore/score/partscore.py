"""MusicXML 4.0 export for orchestral parts with 12 or 48 ticks per quarter."""

import xml.etree.ElementTree as ET
from bisect import bisect_left, bisect_right
from functools import lru_cache
from math import isfinite
from pathlib import Path
from statistics import median

from .notation import _spell, part_names, tag

DIV = 12
TYPES = {
    48: ("whole", 0),
    36: ("half", 1),
    24: ("half", 0),
    18: ("quarter", 1),
    12: ("quarter", 0),
    9: ("eighth", 1),
    6: ("eighth", 0),
    3: ("16th", 0),
}
# Allowed positions within a beat: 16ths, eighth triplets, 16th triplets by half beat.
GRIDS = (
    (0, 3, 6, 9),
    (0, 4, 8),
    (0, 2, 4, 6, 9),
    (0, 3, 6, 8, 10),
    (0, 2, 4, 6, 8, 10),
)
# GM program: written minus concert pitch, then diatonic, chromatic, octave-change.
SHIFTS = {
    **dict.fromkeys((56, 59, 64, 71), (2, -1, -2, 0)),
    **dict.fromkeys((60, 69), (7, -4, -7, 0)),
    65: (9, -5, -9, 0),
    66: (14, -1, -2, -1),
    67: (21, -5, -9, -1),
    **dict.fromkeys((*range(24, 40), 43), (12, 0, 0, -1)),
}
BASS = {*range(32, 40), 42, 43, 47, 57, 58, 70}
TREBLE = {*range(24, 32), 40, 56, 59, 60, 64, 65, 66, 67, 68, 69, 71, 72, 73}
KEYBOARDS = {*range(24), 46}
CLEFS = {"G": 2, "F": 4, "C": 3}


def _lines(part, total):
    uncertain = {tuple(x) for x in part.get("uncertain", [])}
    lines = []
    for i, line in enumerate(part["lines"]):
        notes = sorted(
            (on, dur, pitch, (i, j) in uncertain)
            for j, (on, dur, pitch) in enumerate(line)
        )
        groups = []
        for on, dur, pitch, doubt in notes:
            where = f"part {part['id']!r}, line {i}, tick {on}"
            if dur <= 0:
                raise ValueError(f"non-positive duration in {where}")
            if on < 0 or on + dur > total:
                raise ValueError(f"note outside bars 1..last in {where}")
            if groups and on == groups[-1][0]:
                if on + dur != groups[-1][1]:
                    raise ValueError(f"unequal chord durations in {where}")
                groups[-1][2].append((pitch, doubt))
            elif groups and on < groups[-1][1]:
                raise ValueError(f"overlapping notes in {where}")
            else:
                groups.append([on, on + dur, [(pitch, doubt)]])
        if groups:
            lines.append(groups)
    return lines


def _quantise(groups, bars, beats):
    """Snap a voice to notatable positions; return its groups, tuplets and count."""
    edges = sorted({t for g in groups for t in g[:2]})

    def inside(a, b):
        return [t - a for t in edges[bisect_right(edges, a) :] if t < b]

    total = bars * beats * DIV
    points, windows = {total}, []
    for bar in range(bars):
        beat = 0
        while beat < beats:
            s = (bar * beats + beat) * DIV
            pair = beat + 1 < beats and (beat % 2 == 0 or beats % 2)
            inner = inside(s, s + 2 * DIV) if pair else []
            if inner and set(inner) <= {8, 16}:
                points.update((s, s + 8, s + 16))
                windows.append((s, 24, (0, 8, 16)))
                beat += 2
                continue
            inner = inside(s, s + DIV)
            grid = min(
                GRIDS,
                key=lambda g: sum(min(abs(x - p) for p in (*g, DIV)) for x in inner),
            )
            points.update(s + p for p in grid)
            windows.append((s, DIV, grid))
            beat += 1
    points = sorted(points)

    def near(t):
        i = bisect_right(points, t)
        return min(points[max(i - 1, 0) : i + 1], key=lambda p: abs(p - t))

    out, snapped, last = [], 0, 0
    for on, end, chord in groups:
        a = max(near(on), last)
        if a >= total:  # no room left after crowded notes
            snapped += len(chord)
            continue
        b = max(near(end), points[bisect_right(points, a)])
        snapped += len(chord) * ((a, b) != (on, end))
        out.append((a, b, chord))
        last = b

    edges = sorted({t for g in out for t in g[:2]})
    tuplets = []
    for s, size, grid in windows:
        inner = set(inside(s, s + size))
        if size == 24 and inner:
            tuplets.append((s, s + 24, "quarter"))
        elif grid == (0, 4, 8) and inner & {4, 8}:
            tuplets.append((s, s + DIV, "eighth"))
        elif size == DIV:
            for h in (0, 6):
                if inner & {h + 2, h + 4}:
                    tuplets.append((s + h, s + h + 6, "16th"))
    return out, tuplets, snapped


def _split(t, end, beats):
    """Plain (non-tuplet) values for bar-relative [t, end)."""
    while t < end:
        beat, offset = divmod(t, DIV)
        even = beat % 2 == 0 or beats == 3

        def fits(n):
            if offset:
                return offset + n <= DIV and (offset % 6 == 0 or n in (3, 9))
            if n == 48:
                return beat == 0
            if n == 36:
                return beat == 0 or (beats == 4 and beat == 1)
            return n not in (18, 24) or even

        n = next(n for n in TYPES if n <= end - t and fits(n))
        yield t, n
        t += n


def _events(groups, tuplets, start, beats):
    """Notated pieces of one voice in the bar beginning at tick start."""
    length = beats * DIV
    stop = start + length
    segments, cursor = [], start
    for on, end, chord in groups:
        if end <= start or on >= stop:
            continue
        if on > cursor:
            segments.append((cursor, on, None, cursor, on))
        cursor = min(end, stop)
        segments.append((max(on, start), cursor, chord, on, end))
    if cursor < stop:
        segments.append((cursor, stop, None, cursor, stop))
    if len(segments) == 1 and segments[0][2] is None:
        return [dict(t=0, d=length, chord=None, full=True)]
    events = []
    for a, b, chord, on, end in segments:
        t = a
        while t < b:
            region = next((r for r in tuplets if r[0] <= t < r[1]), None)
            if region:
                e = min(b, region[1])
                unit = {"quarter": 8, "eighth": 4, "16th": 2}[region[2]]
                # A tuplet piece is one or two units long.
                name = region[2]
                if e - t == 2 * unit:
                    name = {"quarter": "half", "eighth": "quarter", "16th": "eighth"}[
                        name
                    ]
                pieces = [(t - start, e - t, name, 0)]
            else:
                e = min([b] + [r[0] for r in tuplets if r[0] > t])
                pieces = [
                    (p, n, *TYPES[n]) for p, n in _split(t - start, e - start, beats)
                ]
            for p, n, name, dot in pieces:
                events.append(
                    dict(
                        t=p,
                        d=n,
                        chord=chord,
                        type=name,
                        dot=dot,
                        tuplet=region,
                        stop=bool(chord) and start + p > on,
                        start=bool(chord) and start + p + n < end,
                    )
                )
            t = e
    return events


FINE_TYPES = {
    192: ("whole", 0),
    144: ("half", 1),
    96: ("half", 0),
    72: ("quarter", 1),
    48: ("quarter", 0),
    36: ("eighth", 1),
    24: ("eighth", 0),
    18: ("16th", 1),
    12: ("16th", 0),
    9: ("32nd", 1),
    6: ("32nd", 0),
    3: ("64th", 0),
}


def _fine_quantise(groups, bars, beats, beat_type):
    """Quantise 48-division events to binary or locally inferred triplet grids."""
    bar_ticks = beats * 48 * 4 // beat_type
    total = bars * bar_ticks
    edges = sorted({t for group in groups for t in group[:2]})
    points = set(range(0, total + 1, 3))
    regions = []

    def inside(a, b):
        left = bisect_right(edges, a)
        right = bisect_left(edges, b)
        return {t - a for t in edges[left:right]}

    # Try longer tuplets first so their points cannot also open smaller groups.
    candidates = []
    for bar in range(bars):
        bar_start = bar * bar_ticks
        bar_end = bar_start + bar_ticks
        for start in range(bar_start, bar_end, 48):
            if start + 96 <= bar_end:
                candidates.append((start, start + 96, "quarter", {32, 64}))
            if start + 48 <= bar_end:
                candidates.append((start, start + 48, "eighth", {16, 32}))
        for start in range(bar_start, bar_end, 24):
            if start + 24 <= bar_end:
                candidates.append((start, start + 24, "16th", {8, 16}))
    candidates.sort(key=lambda x: (-(x[1] - x[0]), x[0]))
    occupied = set()
    for start, end, kind, positions in candidates:
        inner = inside(start, end)
        cells = range(start // 24, end // 24)
        if inner and inner <= positions and not any(cell in occupied for cell in cells):
            regions.append((start, end, kind))
            occupied.update(cells)
            points.update(start + p for p in positions)
    points = sorted(points)

    def near(t):
        i = bisect_right(points, t)
        return min(points[max(i - 1, 0) : i + 1], key=lambda p: abs(p - t))

    out, snapped, last = [], 0, 0
    for on, end, chord in groups:
        a = max(near(on), last)
        if a >= total:
            snapped += len(chord)
            continue
        i = bisect_right(points, a)
        b = max(near(end), points[i] if i < len(points) else total)
        snapped += len(chord) * ((a, b) != (on, end))
        out.append((a, b, chord))
        last = b
    return out, regions, snapped


@lru_cache(maxsize=8192)
def _spelling(start, end, rest, group):
    """Find a short, metrically clear path through the binary note values.

    A locally long dotted value can leave a sequence of tiny remainders. Price
    the rest of the span before choosing, and prefer cuts on strong beats.
    """
    if start == end:
        return 0.0, ()
    best, parts = float("inf"), ()
    for n, (name, dot) in FINE_TYPES.items():
        if start + n > end:
            continue
        plain = n * 2 // 3 if dot else n
        if group == 72:
            if (n == 144 and start == 0) or (n == 72 and start % 72 == 0):
                pass
            elif start // 72 != (start + n - 1) // 72 or (start % 72) % min(24, plain):
                continue
        elif start % min(48, plain) and not (
            dot and n <= 18 and start + n == end and start // 24 == (end - 1) // 24
        ):
            continue
        elif n == 72 and start % 96:
            # In simple time expose the half-bar when the second beat
            # continues just an eighth into the strong third beat.
            continue
        if dot and rest and not (group == 72 and n in (72, 144)):
            continue
        if rest and n == 96 and start % 96 and end > 144:
            continue
        if n < 48 and start // group != (start + n - 1) // group:
            continue
        tail_cost, tail = _spelling(start + n, end, rest, group)
        fee = 1 + .125 * dot
        if start + n != end:
            split = start + n
            fee += .24 * (split % group != 0) + .07 * (split % 24 != 0)
            if group == 48:
                fee += .10 * (split % 96 != 0)
        if fee + tail_cost < best:
            best, parts = fee + tail_cost, ((start,n,name,dot), *tail)
    if not parts:
        raise ValueError(f"Unnotatable binary interval {start}..{end}")
    return best, parts


def _fine_split(start, end, *, rest=False, group=48):
    yield from _spelling(int(start), int(end), rest, group)[1]


def _fine_events(groups, tuplets, start, bar_ticks, group=48, *, pickup=False):
    stop = start + bar_ticks
    segments, cursor = [], start
    for on, end, chord in groups:
        if end <= start or on >= stop:
            continue
        if on > cursor:
            segments.append((cursor, on, None, cursor, on))
        cursor = min(end, stop)
        segments.append((max(on, start), cursor, chord, on, end))
    if cursor < stop:
        segments.append((cursor, stop, None, cursor, stop))
    if not pickup and len(segments) == 1 and segments[0][2] is None:
        return [dict(t=0, d=bar_ticks, chord=None, full=True)]
    events = []
    for a, b, chord, on, end in segments:
        t = a
        while t < b:
            region = next((r for r in tuplets if r[0] <= t < r[1]), None)
            if region:
                e = min(b, region[1])
                unit = {"quarter": 32, "eighth": 16, "16th": 8}[region[2]]
                name = region[2]
                if e - t == 2 * unit:
                    name = {"quarter": "half", "eighth": "quarter", "16th": "eighth"}[
                        name
                    ]
                pieces = [(t - start, e - t, name, 0)]
            else:
                e = min([b] + [r[0] for r in tuplets if r[0] > t])
                pieces = list(_fine_split(t - start, e - start, rest=chord is None, group=group))
            for p, n, name, dot in pieces:
                events.append(
                    dict(
                        t=p,
                        d=n,
                        chord=chord,
                        type=name,
                        dot=dot,
                        tuplet=region,
                        stop=bool(chord) and start + p > on,
                        start=bool(chord) and start + p + n < end,
                    )
                )
            t = e
    return events


def _beams(events, div=DIV, group=None, separate_tuplets=False):
    group = div if group is None else group
    short = ("eighth", "16th", "32nd", "64th") if div == 48 else ("eighth", "16th")
    for level in range(1, len(short) + 1):
        names = short[level - 1 :]

        def joined(i, j):
            if not 0 <= j < len(events):
                return False
            a, b = events[i], events[j]
            return bool(
                b["chord"]
                and b["type"] in names
                and a["t"] // group == b["t"] // group
                and (not separate_tuplets or a["chord"])
                and (not separate_tuplets or a.get("tuplet") == b.get("tuplet"))
            )

        for i, event in enumerate(events):
            if not event["chord"] or event["type"] not in names:
                continue
            left, right = joined(i, i - 1), joined(i, i + 1)
            if left or right:
                value = "continue" if left and right else "end" if left else "begin"
            elif level >= 2 and "beams" in event:
                if div == 48:
                    first_beam = event["beams"][0][1]
                    forward = first_beam == "begin" or (
                        first_beam != "end" and event["t"] % (div >> (level - 1)) == 0
                    )
                else:
                    forward = event["t"] % 6 == 0
                value = "forward hook" if forward else "backward hook"
            else:
                continue
            event.setdefault("beams", []).append((level, value))


def _voice(
    measure,
    events,
    voice,
    staff,
    shift,
    fifths,
    div=DIV,
    beam_group=None,
    separate_tuplets=False,
    hide_rests=False,
):
    _beams(events, div, beam_group, separate_tuplets)
    for i, event in enumerate(events):
        tuplet = event.get("tuplet")
        first = tuplet and (not i or events[i - 1].get("tuplet") != tuplet)
        last = tuplet and (
            i + 1 == len(events) or events[i + 1].get("tuplet") != tuplet
        )
        for k, (pitch, doubt) in enumerate(event["chord"] or [(None, False)]):
            note = tag(measure, "note")
            if pitch is None and hide_rests:
                note.set("print-object", "no")
            if k:
                tag(note, "chord")
            if pitch is None:
                tag(note, "rest", **({"measure": "yes"} if event.get("full") else {}))
            else:
                step, alter, octave = _spell(pitch + shift, fifths)
                if not 0 <= octave <= 9:
                    raise ValueError(f"pitch {pitch} is outside the notatable range")
                node = tag(note, "pitch")
                tag(node, "step", step)
                if alter:
                    tag(node, "alter", alter)
                tag(node, "octave", octave)
            tag(note, "duration", event["d"])
            ties = [x for x in ("stop", "start") if event.get(x)]
            for tie in ties:
                tag(note, "tie", type=tie)
            tag(note, "voice", voice)
            if not event.get("full"):
                tag(note, "type", event["type"])
                if event["dot"]:
                    tag(note, "dot")
            if tuplet:
                mod = tag(note, "time-modification")
                tag(mod, "actual-notes", 3)
                tag(mod, "normal-notes", 2)
                tag(mod, "normal-type", tuplet[2])
            if doubt:
                tag(note, "notehead", "normal", parentheses="yes")
            if staff:
                tag(note, "staff", staff)
            if not k:
                for level, value in event.get("beams", []):
                    tag(note, "beam", value, number=str(level))
            marks = [("tied", x) for x in ties]
            if not k:
                marks += [("tuplet", "start")] * bool(first)
                marks += [("tuplet", "stop")] * bool(last)
            if marks:
                notations = tag(note, "notations")
                for name, kind in marks:
                    extra = (
                        {"bracket": "yes"}
                        if (name, kind) == ("tuplet", "start")
                        else {}
                    )
                    tag(notations, name, type=kind, **extra)


def _staves(lines, program):
    """Assign quantised lines to at most four voices on each staff."""
    keyboard = program in KEYBOARDS
    staves = [[], []] if keyboard else [[]]
    for groups, tuplets, _ in lines:
        pitches = [p for g in groups for p, _ in g[2]]
        if not pitches:
            continue
        home = staves[int(keyboard and median(pitches) < 60)]
        staff = next((s for s in [home, *staves] if len(s) < 4), None)
        if staff is not None:
            staff.append((groups, tuplets))
            continue
        for i, (other, regions) in enumerate(home):
            merged = sorted(other + groups, key=lambda g: g[0])
            if all(a[1] <= b[0] for a, b in zip(merged, merged[1:])) and all(
                r in regions for r in tuplets
            ):
                home[i] = (merged, regions)
                break
        else:
            raise ValueError("more than four simultaneous voices on a staff")
    return staves


def _clefs(staves, program):
    if len(staves) == 2:
        return ["G", "F"]
    if program == 41:
        return ["C"]
    pitches = [p for groups, _ in staves[0] for g in groups for p, _ in g[2]]
    low = bool(pitches) and median(pitches) < 57
    return ["F" if program in BASS or (program not in TREBLE and low) else "G"]


def _key(attrs, key, shift):
    fifths, mode = key
    if shift:
        fifths += shift * 7 % 12
        while fifths > 6:
            fifths -= 12
        while fifths < -6:
            fifths += 12
    node = tag(attrs, "key")
    tag(node, "fifths", fifths)
    tag(node, "mode", mode)
    return fifths


def _family(program):
    return next(
        (
            r.start
            for r in (range(40, 48), range(56, 64), range(64, 80))
            if program in r
        ),
        None,
    )


def _tempo_value(value, label):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{label} must be a positive finite number")
    try:
        value = float(value)
    except OverflowError as exc:
        raise ValueError(f"{label} must be a positive finite number") from exc
    if not isfinite(value) or value <= 0:
        raise ValueError(f"{label} must be a positive finite number")
    return value


def _metronome(measure, bpm, unit):
    """The printed conducting beat can differ from MusicXML's playback quarter."""
    quarters = {
        "eighth": 0.5,
        "quarter": 1,
        "dotted-quarter": 1.5,
        "half": 2,
        "dotted-half": 3,
    }
    if not isinstance(unit, str) or unit not in quarters:
        raise ValueError(f"Unsupported tempo unit {unit!r}")
    direction = tag(measure, "direction", placement="above")
    metro = tag(tag(direction, "direction-type"), "metronome")
    tag(metro, "beat-unit", unit.removeprefix("dotted-"))
    if unit.startswith("dotted-"):
        tag(metro, "beat-unit-dot")
    # Retain the precision of hand-edited and older scores. The estimated
    # conducting beat for a player is rounded to a whole metronome marking.
    rate = round(bpm, 2) if unit == "quarter" else max(1, round(bpm / quarters[unit]))
    tag(metro, "per-minute", rate)
    tag(direction, "sound", tempo=str(bpm))


def export(score, path):
    parts, count, beats = score["parts"], score["bars"], score["beats"]
    div = score.get("divisions", DIV)
    beat_type = score.get("beat_type", 4)
    if isinstance(div, bool) or not isinstance(div, int):
        raise ValueError("divisions must be the integer 12 or 48")
    if div == 48 and (isinstance(beat_type, bool) or not isinstance(beat_type, int)):
        raise ValueError("beat_type must be an integer")
    fine = div == 48
    if not parts or count < 1 or beats < 1 or div not in (DIV, 48):
        raise ValueError("need parts, at least one bar and divisions 12 or 48")
    if (not fine and beat_type != 4) or (fine and beat_type not in (2, 4, 8)):
        raise ValueError("need parts, at least one bar and a quarter-note beat")
    explicit_tempi = None
    if "tempo_marks" in score:
        explicit_tempi = {}
        marks = score["tempo_marks"]
        if not isinstance(marks, list):
            raise ValueError("tempo_marks must be a list of [bar, bpm] pairs")
        for pair in marks:
            if not isinstance(pair, (list, tuple)) or len(pair) != 2:
                raise ValueError("each tempo mark must be a [bar, bpm] pair")
            bar, bpm = pair
            if (
                isinstance(bar, bool)
                or not isinstance(bar, int)
                or not 0 <= bar < count
            ):
                raise ValueError(
                    f"tempo mark bar index {bar!r} is outside 0..{count - 1}"
                )
            bpm = _tempo_value(bpm, f"tempo at bar {bar}")
            if bar in explicit_tempi and explicit_tempi[bar] != bpm:
                raise ValueError(f"conflicting tempo marks at bar {bar}")
            explicit_tempi[bar] = bpm
        if 0 not in explicit_tempi:
            explicit_tempi[0] = _tempo_value(score["bpm"], "initial tempo")
    length = beats * DIV if not fine else beats * div * 4 // beat_type
    pickup = score.get("pickup_ticks")
    if pickup is not None:
        if not fine:
            raise ValueError("pickup_ticks is supported only with divisions 48")
        if (
            isinstance(pickup, bool)
            or not isinstance(pickup, int)
            or pickup <= 0
            or pickup >= length
            or pickup % 3
        ):
            raise ValueError(
                f"pickup_ticks must be a positive multiple of 3 less than {length}"
            )
    changes = {c["bar"]: (c["fifths"], c["mode"]) for c in score.get("changes", [])}
    root = ET.Element("score-partwise", version="4.0")
    tag(tag(root, "work"), "work-title", score["title"])
    tag(root, "movement-title", score["title"])
    tag(tag(tag(root, "identification"), "encoding"), "software", "Rescore")
    listing = tag(root, "part-list")
    families = [_family(p["program"]) for p in parts]
    written = snapped = 0
    group = 0
    for index, (data, name) in enumerate(zip(parts, part_names(parts), strict=True)):
        program, family = data["program"], families[index]
        joins = family is not None and family in families[index + 1 : index + 2]
        if joins and (not index or families[index - 1] != family):
            group += 1
            node = tag(listing, "part-group", type="start", number="1")
            tag(node, "group-symbol", "bracket")
            tag(node, "group-barline", "yes")
        pid = f"P{index + 1}"
        entry = tag(listing, "score-part", id=pid)
        tag(entry, "part-name", name)
        tag(tag(entry, "score-instrument", id=pid + "-I1"), "instrument-name", name)
        midi = tag(entry, "midi-instrument", id=pid + "-I1")
        channel = index % 15 + 1
        tag(midi, "midi-channel", channel + (channel >= 10))
        tag(midi, "midi-program", program + 1)
        if not joins and index and family is not None and families[index - 1] == family:
            tag(listing, "part-group", type="stop", number="1")

        source = _lines(data, count * length)
        if pickup is not None:
            pickup_start = length - pickup
            if any(
                group[0] < pickup_start
                for groups in source
                for group in groups
            ):
                raise ValueError(
                    f"notes in part {data['id']!r} begin before pickup tick {pickup_start}"
                )
        if fine:
            lines = [_fine_quantise(g, count, beats, beat_type) for g in source]
        else:
            lines = [_quantise(g, count, beats) for g in source]
        snapped += sum(x[2] for x in lines)
        written += sum(len(g[2]) for x in lines for g in x[0])
        staves = _staves(lines, program)
        shift, diatonic, chromatic, octave = SHIFTS.get(program, (0, 0, 0, 0))
        key = (score["fifths"], score["mode"])
        part = tag(root, "part", id=pid)
        measures = (
            [(0, length - pickup, pickup, "0", True)]
            + [(bar, bar * length, length, str(bar), False) for bar in range(1, count)]
            if pickup is not None
            else [(bar, bar * length, length, str(bar + 1), False) for bar in range(count)]
        )
        for measure_index, start, measure_length, number, implicit in measures:
            attributes = {"number": number}
            if implicit:
                attributes["implicit"] = "yes"
            measure = tag(part, "measure", **attributes)
            if not implicit and pickup is not None:
                key = changes.get(measure_index, key)
            elif not implicit:
                key = changes.get(measure_index + 1, key)
            if measure_index == 0:
                attrs = tag(measure, "attributes")
                tag(attrs, "divisions", div)
                fifths = _key(attrs, key, shift)
                time = tag(attrs, "time")
                tag(time, "beats", beats)
                tag(time, "beat-type", beat_type if fine else 4)
                if len(staves) == 2:
                    tag(attrs, "staves", 2)
                for i, sign in enumerate(_clefs(staves, program), 1):
                    clef = tag(attrs, "clef", number=str(i))
                    tag(clef, "sign", sign)
                    tag(clef, "line", CLEFS[sign])
                if shift:
                    node = tag(attrs, "transpose")
                    tag(node, "diatonic", diatonic)
                    tag(node, "chromatic", chromatic)
                    if octave:
                        tag(node, "octave-change", octave)
                if not index and explicit_tempi is None:
                    direction = tag(measure, "direction", placement="above")
                    metro = tag(tag(direction, "direction-type"), "metronome")
                    tag(metro, "beat-unit", "quarter")
                    tag(metro, "per-minute", round(score["bpm"], 2))
                    tag(direction, "sound", tempo=str(score["bpm"]))
                if data.get("remark"):
                    direction = tag(measure, "direction", placement="above")
                    tag(tag(direction, "direction-type"), "words", data["remark"])
            elif not implicit and (
                measure_index if pickup is not None else measure_index + 1
            ) in changes:
                fifths = _key(tag(measure, "attributes"), key, shift)
            if not index and explicit_tempi is not None and measure_index in explicit_tempi:
                _metronome(measure, explicit_tempi[measure_index], score.get("tempo_unit", "quarter"))
            if not index and explicit_tempi is None and score.get("beat_durations"):
                for beat in range(beats):
                    offset = beat * DIV
                    if implicit:
                        offset -= length - measure_length
                        if offset < 0:
                            continue
                    seconds = score["beat_durations"][measure_index * beats + beat]
                    sound = tag(measure, "sound", tempo=str(round(60 / seconds, 3)))
                    if offset:
                        tag(sound, "offset", offset)
            first = True
            beam_group = div
            if fine and beat_type == 8 and beats in (3, 6):
                beam_group = 3 * div * 4 // beat_type
            for s, voices in enumerate(staves):
                rendered = []
                for groups, tuplets in voices or [([], [])]:
                    events = (
                        _fine_events(
                            groups, tuplets, start, measure_length, beam_group,
                            pickup=implicit and score.get("engraving", False),
                        )
                        if fine
                        else _events(groups, tuplets, start, beats)
                    )
                    rendered.append(events)
                # A silent voice still advances time, but only an entirely
                # silent staff should show a measure rest. Treat hands separately.
                sounding = [any(e["chord"] for e in events) for events in rendered]
                for v, events in enumerate(rendered):
                    hide_rests = not sounding[v] and (any(sounding) or v > 0)
                    if not first:
                        tag(tag(measure, "backup"), "duration", measure_length)
                    first = False
                    _voice(
                        measure,
                        events,
                        s * 4 + v + 1,
                        s + 1 if len(staves) == 2 else None,
                        shift,
                        fifths,
                        div=div,
                        beam_group=beam_group,
                        separate_tuplets=fine,
                        hide_rests=hide_rests,
                    )
            if measure_index == count - 1:
                tag(
                    tag(measure, "barline", location="right"),
                    "bar-style",
                    "light-heavy",
                )
    if score.get("engraving"):
        from .engraving import apply

        apply(root, score)
    ET.indent(root)
    Path(path).write_bytes(ET.tostring(root, encoding="utf-8", xml_declaration=True))
    return {"parts": len(parts), "notes": written, "snapped": snapped}
