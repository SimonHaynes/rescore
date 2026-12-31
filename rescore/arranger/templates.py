"""Phrase planning, register selection and idiomatic accompaniment."""

import itertools
from statistics import mean

from .backing import beat_durations, inner_player, pulse_ticks, source_parts
from .instruments import ENSEMBLES, LEVELS, PARTS
from ..score.sheet import CHORDS, DIV

LEADS = {"wind-quintet": "fl", "brass-quintet": "t1", "orchestra": "v1", "piano": "rh"}
DYNAMICS = ["p", "mp", "mf", "f"]


def _roles(ensemble, lead, phrase, energy, meter):
    """Keep the theme in one part. Vary the colour behind it in four-bar phrases."""
    ids = ENSEMBLES[ensemble]
    roles = {lead: "lead"}
    if ensemble == "piano":
        roles["lh" if lead == "rh" else "rh"] = "keyboard"
        return roles
    remaining = sorted(
        (k for k in ids if k != lead), key=lambda k: (PARTS[k].center, k)
    )
    roles[remaining.pop(0)] = "bass"
    if ensemble == "orchestra":
        # Alternate string, woodwind and mixed backings. Only one part plays
        # a broken chord at a time, even in the full texture.
        groups = (
            ("vc", "va", "v2", "cl", "hn", "fl"),
            ("bn", "cl", "hn", "ob", "va", "v2"),
            ("vc", "t1", "va", "v2", "hn", "tb"),
            ("tb", "fl", "cl", "bn", "va", "ob"),
        )
        group = groups[phrase % len(groups)]
        order = [k for k in group if k in remaining]
        count = min(len(order), 3 + round(3 * energy))
        for key, role in zip(
            order[:count],
            ("sustain", "pulse", "sustain", "figure", "sustain", "sustain"),
        ):
            roles[key] = role
        for key in remaining:
            roles.setdefault(key, "rest")
    else:
        # Keep one harmonic anchor. In triple time the two upper parts can
        # articulate the light second and third beats of the waltz together.
        patterns = (
            ("sustain", "pulse", "pulse" if meter == 3 else "sustain"),
            ("pulse", "sustain", "figure"),
            ("sustain", "figure", "pulse"),
            ("pulse", "sustain", "sustain"),
        )
        roles.update(zip(remaining, patterns[phrase % 4], strict=True))
        if energy < 0.38:
            roles[remaining[-1]] = "rest"
    return roles


def plan(sheet, ensemble="wind-quintet", ability="advanced", *, lead=None):
    """Assign one melody player and phrase-by-phrase accompaniment."""
    if ensemble not in ENSEMBLES or ability not in LEVELS:
        raise ValueError("Unknown ensemble or ability")
    lead = lead or LEADS[ensemble]
    if lead not in ENSEMBLES[ensemble]:
        raise ValueError(
            f"Choose a lead in {ensemble} from {', '.join(ENSEMBLES[ensemble])}"
        )
    bars = sheet["bars"]
    if not bars or sheet["meter"] not in (2, 3, 4) or not 20 <= sheet["bpm"] <= 300:
        raise ValueError("Expected bars in 2/4, 3/4 or 4/4 with tempo 20–300")
    has_inner = any(b.get("response") for b in bars)
    sections = []
    for i in range(0, len(bars), 4):
        phrase = bars[i : i + 4]
        energy = mean(b.get("texture", {}).get("level", b["energy"]) for b in phrase)
        density = mean(b.get("texture", {}).get("density", 8) for b in phrase)
        roles = _roles(ensemble, lead, i // 4, min(energy, density / 7), sheet["meter"])
        if has_inner:
            mid = inner_player(roles)
            if mid:
                if roles[mid] == "pulse" and not any(
                    r == "pulse" for k, r in roles.items() if k != mid
                ):
                    replacement = next(
                        (k for k, r in roles.items() if r == "figure"), None
                    )
                    if replacement:
                        roles[replacement] = "pulse"
                roles[mid] = "inner"
        if density < 3.5:
            for key in roles:
                if roles[key] == "figure":
                    roles[key] = "rest"
        sections.append(
            {
                "bar": i + 1,
                "roles": roles,
                "dynamic": DYNAMICS[min(3, round(energy * 3))],
            }
        )
    return {"ensemble": ensemble, "ability": ability, "sections": sections}


def _melody(bars, length, step):
    raw = [
        (i * length + t, d, p) for i, b in enumerate(bars) for t, d, p in b["melody"]
    ]
    if step == 1:
        return raw
    notes = []
    for t, d, p in raw:
        start = round(t / step) * step
        end = round((t + d) / step) * step
        if end <= start:
            continue
        if notes:
            prev = notes[-1]
            gap = start - (prev[0] + prev[1])
            if gap < 0:
                prev[1] = start - prev[0]
            if prev[1] <= 0:
                notes.pop()
        notes.append([start, end - start, p])
    return notes


def _slice(line, start, end):
    return [
        (max(start, t), min(t + d, end) - max(start, t), p)
        for t, d, p in line
        if t < end and t + d > start
    ]


def _register(notes, player, level, *, backing=False, lead_pitch=None):
    """Choose an octave path jointly, preserving intervals where the range permits."""
    if not notes:
        return []
    low, high = player.limits(level)
    preferred = player.center + (2 if player.breath else 0)
    if backing:
        preferred = player.center - 3
    octave = round((preferred - mean(p for _, _, p in notes)) / 12) * 12
    states = {None: 0}
    back = []
    for i, (t, d, pitch) in enumerate(notes):
        solo = [v for v in lead_pitch[t : t + d] if v is not None] if lead_pitch else []
        choices = range(low + (pitch - low) % 12, high + 1, 12)
        contour = pitch - notes[i - 1][2]
        costs, links = {}, {}
        for q in choices:

            def transition(prev, q=q, contour=contour):
                if prev is None:
                    return 0
                leap = q - prev
                limit = {"beginner": 5, "intermediate": 7, "advanced": 9}[level]
                return 0.15 * abs(leap - contour) + max(abs(leap) - limit, 0) ** 2

            cost, prev = min((s + transition(p), p) for p, s in states.items())
            costs[q] = (
                cost + 0.021 * (q - preferred) ** 2 + 0.10 * abs(q - pitch - octave)
            )
            if backing:
                costs[q] += 0.09 * abs(q - pitch)
                if solo:
                    costs[q] += 10 * (q in solo) + 5 * sum(q >= v for v in solo) / len(
                        solo
                    )
            links[q] = prev
        states = costs
        back.append(links)
    q = min(states, key=states.get)
    out = []
    for (t, d, _), links in zip(reversed(notes), reversed(back)):
        out.append([t, d, q])
        q = links[q]
    return out[::-1]


def _pattern(role, at, span, phase, meter, step, ending):
    """Accompaniment attacks within one chord. Degree -1 selects its bass."""
    if ending or role == "sustain":
        return [(0, span, -1 if role in ("bass", "keyboard") else 1)]
    if role == "bass":
        if meter == 3:
            return [(0, min(8, span), -1)]
        if span == 16 and phase % 2:
            return [(0, 8, -1), (8, 8, 2)]
        return [(0, span, -1)]
    if role == "pulse":
        # Allow the downbeat to speak before the lighter upper voices.
        beats = range(4, meter * DIV, 4 if meter == 3 else 8)
        return [(t - at, DIV, 2) for t in beats if at <= t < at + span]
    if role == "keyboard" and meter == 3:
        return [(t, 4, -1 if t == 0 else 1) for t in range(0, span, 4)]
    # Repeat a single pattern within a phrase so the accompaniment has a
    # recognisable rhythm. Quicker subdivisions belong to the piano alone.
    unit = 2 if role == "keyboard" and step <= 2 and phase % 2 else 4
    degrees = (0, 2, 1, 2) if phase % 2 == 0 else (0, 1, 2, 1)
    return [
        (t, unit, -1 if t == 0 and role == "keyboard" else degrees[(t // unit) % 4])
        for t in range(0, span, unit)
    ]


def _choose(player, level, prev, pcs, target, sounding, role, melody):
    low, high = player.limits(level)
    center = player.center - (4 if role == "bass" else 2)

    def cost(p):
        distance = abs(p - prev) if prev else 0
        penalty = (
            0.21 * distance
            + 0.025 * (p - center) ** 2
            + 0.6 * max(0, distance - 7) ** 2
        )
        penalty += (p % 12 != target) * (15 if role == "bass" else 2.6)
        if melody:
            # Favour separation throughout the note, including a descending
            # tune over a held chord. Lower soloists may need backing above.
            penalty += 10 * (p in melody)
            penalty += sum(
                1.5 * (q % 12 == p % 12)
                + 4 * (abs(q - p) == 1)
                + (3 if p > q and low < q else 0)
                for q in melody
            ) / len(melody)
        if role != "bass" and p % 12 in {q % 12 for q in sounding}:
            penalty += 1.5
        if role in ("figure", "keyboard") and p == prev:
            penalty += 2
        for q in sounding:
            if abs(p - q) <= 1:
                penalty += 4
            if p % 12 == q % 12:
                penalty += 0.78
            if abs(p - q) % 12 in (1, 11):
                penalty += 1.6
        return penalty

    return min((p for p in range(low, high + 1) if p % 12 in pcs), key=cost)


def _simplify(notes, player, level, bars, length):
    """Use the original pitch class when possible, chord tones to bridge hard leaps."""
    low, high = player.limits(level)
    limit = 7 if level == "beginner" else 9
    prev = None
    end = 0
    for i, note in enumerate(notes):
        t, d, p = note
        if (
            prev is not None
            and t >= end
            and t - end < DIV
            and abs(p - prev) > limit
            and (i + 1 == len(notes) or notes[i + 1][0] != t)
        ):
            bar = bars[t // length]
            _, root, quality, _ = next(
                ch for ch in reversed(bar["chords"]) if ch[0] <= t % length
            )
            legal = {(root + x) % 12 for x in CHORDS[quality]} | {p % 12}
            choices = [
                q
                for q in range(low, high + 1)
                if q % 12 in legal and abs(q - prev) <= limit
            ]
            if choices:
                note[2] = min(
                    choices, key=lambda q: (q % 12 != p % 12, q == prev, abs(q - p))
                )
        prev, end = note[2], t + d


def _breathe(notes, bpm, step):
    maximum = max(8, int(10 * bpm / 60) * DIV)
    gap = max(step, 2 if bpm > 100 else 1)
    out = []
    since = 0
    for t, d, p in notes:
        if not out or out[-1][0] + out[-1][1] < t:
            since = t
        if t + d - since > maximum and out and t > since:
            # Take a breath at the last long note, or trade one short note for a rest.
            for event in reversed(out):
                if event[0] + event[1] <= max(since, t + d - maximum):
                    break
                if event[1] >= gap * 2:
                    since = event[0] + event[1]
                    event[1] -= gap
                    break
            if t + d - since > maximum:
                if out[-1][1] > gap:
                    out[-1][1] -= gap
                else:
                    out.pop()
                since = t
        while d > maximum:
            out.append([t, maximum - gap, p])
            t += maximum
            d -= maximum
            since = t
        out.append([t, d, p])
    return out


def arrange(sheet, layout):
    ensemble, level = layout["ensemble"], layout["ability"]
    step = LEVELS[level]
    meter = sheet["meter"]
    length = meter * DIV
    bars = sheet["bars"]
    total = len(bars) * length
    melody = _slice(_melody(bars, length, step), 0, total)
    parts = {
        key: {"notes": [], "marks": [], "detached": []} for key in ENSEMBLES[ensemble]
    }
    # Store pitch occupancy at each tick so later voices can avoid doubling and clashes.
    sounding = [[] for _ in range(total)]
    pickup = round(sheet.get("pickup", 0) / step) * step

    def add(key, t, d, p):
        if t < pickup:
            d -= pickup - t
            t = pickup
            if d <= 0:
                return
        parts[key]["notes"].append([t, d, p])
        for at in range(t, t + d):
            sounding[at].append(p)

    sections = layout["sections"]
    if not sections:
        raise ValueError("Missing phrase assignments")
    lead = None
    for section in sections:
        roles = section["roles"]
        if set(roles) != set(parts) or list(roles.values()).count("lead") != 1:
            raise ValueError("Each section needs all instruments and exactly one lead")
        key = next(k for k, r in roles.items() if r == "lead")
        if lead is not None and key != lead:
            raise ValueError(
                "Use the same lead throughout. Regenerate the plan with --lead to choose a player."
            )
        lead = key
    # Register the entire tune at once. A sustained note can cross any number
    # of section boundaries without being re-attacked or changing octave.
    lead_pitch = [None] * total
    for t, d, p in _register(melody, PARTS[lead], level):
        add(lead, t, d, p)
        lead_pitch[t : t + d] = [p] * d

    # Reserve the whole bar when a line is present, including its written rests.
    # An empty bar can still use generated accompaniment.
    captured = source_parts(
        sheet,
        layout,
        step,
        lambda notes, player, ability: _register(
            notes, player, ability, backing=True, lead_pitch=lead_pitch
        ),
    )
    occupied = [set() for _ in bars]
    for key, notes in captured.items():
        for t, d, p in notes:
            add(key, t, d, p)
            for i in range(t // length, (t + d - 1) // length + 1):
                occupied[i].add(key)
    for number, section in enumerate(sections):
        first = section["bar"] - 1
        stop = (
            sections[number + 1]["bar"] - 1 if number + 1 < len(sections) else len(bars)
        )
        roles = section["roles"]
        if set(roles.values()) - {
            "lead",
            "rest",
            "sustain",
            "inner",
            "pulse",
            "figure",
            "bass",
            "keyboard",
        }:
            raise ValueError("Unknown instrument role")
        if (number == 0 and first != 0) or not 0 <= first < stop <= len(bars):
            raise ValueError("Sections must start at bar 1 and progress in order")
        for key, role in roles.items():
            if role == "rest":
                continue
            dyn = DYNAMICS.index(section["dynamic"])
            mark = DYNAMICS[max(1, dyn) if role == "lead" else max(0, dyn - 1)]
            marks = parts[key]["marks"]
            if not marks or mark != marks[-1][1]:
                marks.append([first * length, mark])
        for i in range(first, stop):
            bar = bars[i]
            start = i * length
            topline = _slice(melody, start, start + length)
            if (not topline and bar["energy"] < 0.04) or start < pickup:
                continue
            chords = bar["chords"]
            if not chords or chords[0][0] != 0:
                raise ValueError(f"Missing opening chord in bar {i + 1}")
            if any(at % 4 or not 0 <= at < length for at, *_ in chords) or any(
                c[0] >= n[0] for c, n in itertools.pairwise(chords)
            ):
                raise ValueError(
                    f"Expected chord changes on successive beats in bar {i + 1}"
                )
            rhythm = pulse_ticks(bar, meter, step)
            # A long final chord should be allowed to decay without new pulses.
            cadence = (
                bool(bar.get("texture"))
                and i >= len(bars) - 3
                and len(topline) == 1
                and topline[0][1] == length
                and len(chords) == 1
            )
            for rank, (key, role) in enumerate(roles.items()):
                if role in ("lead", "rest") or key in occupied[i]:
                    continue
                player = PARTS[key]
                notes = parts[key]["notes"]
                if role == "inner" or (cadence and role in ("figure", "pulse")):
                    role = "sustain"
                if bar.get("texture", {}).get("density", 6) < 2.5 and role in (
                    "pulse",
                    "figure",
                ):
                    continue
                # Thin the backing under fast runs. Leave the motion to the soloist.
                if role == "figure" and len(topline) > meter:
                    role = "sustain"
                for j, (at, root, quality, bass) in enumerate(chords):
                    end = chords[j + 1][0] if j + 1 < len(chords) else length
                    pcs = [(root + x) % 12 for x in CHORDS[quality]]
                    pattern = _pattern(
                        role,
                        at,
                        end - at,
                        number,
                        meter,
                        step,
                        i == len(bars) - 1 and end == length,
                    )
                    if role == "pulse" and rhythm and i != len(bars) - 1:
                        pattern = [
                            (
                                t - at,
                                min(2 if step <= 2 and meter != 3 else 4, end - t),
                                2,
                            )
                            for t in rhythm
                            if at <= t < end
                        ]
                    for rel, d, degree in pattern:
                        t = start + at + rel
                        if role == "sustain" and rank > 2:
                            degree = 3 if len(pcs) == 4 else 2
                        if role == "pulse" and rank % 2:
                            degree = 1
                        target = bass if degree < 0 else pcs[degree]
                        prev = next((q for a, _, q in reversed(notes) if a < t), None)
                        line = [q for q in lead_pitch[t : t + d] if q is not None]
                        p = _choose(
                            player, level, prev, pcs, target, sounding[t], role, line
                        )
                        if (
                            ensemble == "orchestra"
                            and rank >= 4
                            and (
                                p in line
                                or (
                                    line
                                    and p > min(line)
                                    and PARTS[lead].center >= player.center
                                )
                            )
                        ):
                            # An extra colour can sit out if it would obscure the tune.
                            continue
                        add(key, t, d, p)
                        if d <= DIV and (
                            role == "pulse"
                            or (
                                role == "keyboard"
                                and meter == 3
                                and rel > 0
                                and d == DIV
                            )
                        ):
                            parts[key]["detached"].append(t)
                        # Keep the piano accompaniment in the free hand.
                        if (
                            role == "keyboard"
                            and level != "beginner"
                            and (
                                key == "rh"
                                or (meter == 3 and rel > 0)
                                or i == len(bars) - 1
                                or (meter == 4 and rel % 8 == 4 and d == DIV)
                            )
                        ):
                            tones = [
                                q
                                for q in range(p + (5 if p < 43 else 3), p + 10)
                                if q % 12 in pcs and q <= player.limits(level)[1]
                            ]
                            if tones:
                                add(
                                    key,
                                    t,
                                    d,
                                    min(
                                        tones,
                                        key=lambda q: (
                                            q % 12 in [s % 12 for s in sounding[t]],
                                            q,
                                        ),
                                    ),
                                )
    bpm = min(
        sheet["bpm"], {"beginner": 92, "intermediate": 126, "advanced": 300}[level]
    )
    for key, part in parts.items():
        part["notes"].sort(key=lambda n: n[0])
        if level != "advanced" and key != lead:
            _simplify(part["notes"], PARTS[key], level, bars, length)
        if PARTS[key].breath:
            part["notes"] = _breathe(part["notes"], bpm, step)
    return {
        "title": sheet["title"],
        "ensemble": ensemble,
        "ability": level,
        "meter": meter,
        "bpm": bpm,
        "beat_durations": beat_durations(bpm, sheet)
        if any("texture" in b for b in bars)
        else [],
        "fifths": sheet["fifths"],
        "mode": sheet["mode"],
        "changes": sheet.get("changes", []),
        "bars": len(bars),
        "parts": parts,
    }
