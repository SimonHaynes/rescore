"""Choose source parts and reuse their musical timing within the target ensemble."""

import itertools
import math

from .instruments import PARTS
from ..score.sheet import CHORDS, DIV


def inner_player(roles):
    """Prefer a middle tessitura and keep the same desk across backing changes."""
    options = [k for k, v in roles.items() if v not in ("lead", "bass", "keyboard")]
    if "t2" in roles and "hn" in options:
        return "hn"
    return min(options, key=lambda k: abs(PARTS[k].center - 62), default=None)


def material(sheet, label, step):
    """Keep coherent notes and supported passing tones, discarding melody leakage."""
    width = sheet["meter"] * DIV
    length = width * len(sheet["bars"])
    tune = [None] * length
    tones = [()] * length
    for i, b in enumerate(sheet["bars"]):
        start = i * width
        for t, d, p in b["melody"]:
            tune[start + t : start + t + d] = [p % 12] * d
        for t, root, name, _ in b["chords"]:
            pcs = {(root + x) % 12 for x in CHORDS[name]}
            tones[start + t : start + width] = [pcs] * (width - t)
    line = []
    for i, b in enumerate(sheet["bars"]):
        support = b.get(label + "_support", [])
        for j, (t, d, p) in enumerate(b.get(label, [])):
            a = round((i * width + t) / step) * step
            end = min(length, round((i * width + t + d) / step) * step)
            if end <= a or a < 0 or (line and a < sum(line[-1][:2])):
                continue
            confidence = support[j] if j < len(support) else None
            if confidence is not None and confidence < 0.41:
                continue
            chord = sum(p % 12 in pcs for pcs in tones[a:end]) / (end - a)
            # An independently articulated step in a joint inner line can be
            # a suspension or extension, even if the simplified chord omits it.
            connected = (
                label == "response"
                and bool(sheet.get("phrase_tracking"))
                and confidence is not None
                and confidence >= 0.82
                and d <= DIV * 2
                and all(u != t for u, _, _ in b["melody"])
                and any(
                    k < len(support)
                    and support[k] >= 0.7
                    and 0 < abs(q - p) <= 2
                    and min(abs(u - t - d), abs(t - u - v)) <= DIV // 2
                    for k, (u, v, q) in enumerate(b[label])
                    if abs(k - j) == 1
                )
            )
            # A suspension or a passing tone needs more evidence than a chord tone.
            if (
                chord < 0.5
                and not connected
                and not (confidence is not None and confidence >= 0.7 and d <= DIV)
            ):
                continue
            if label == "response":
                if not connected and sum(q == p % 12 for q in tune[a:end]) > 0.55 * (
                    end - a
                ):
                    continue
                if d < 2 and (confidence is None or confidence < 0.8):
                    continue
            line.append((a, end - a, p))
    return line


def pulse_ticks(bar, meter, step):
    """Use local accents, including recurring offbeats, for a single rhythmic voice."""
    texture = bar.get("texture")
    if not texture:
        return []
    scores = texture["accents"]
    # Keep the downbeat open for the bass. A short grace before a strong beat
    # should not become its own chord, so pool nearby attacks on the playing grid.
    unit = DIV if meter == 3 else max(2, step)
    candidates = []
    for t in range(unit, meter * DIV, unit):
        value = 0.7 * scores[t] + 0.3 * max(scores[t - 1 : t + 2])
        if meter == 3 and t % DIV == 0:
            value += 0.18
        if value >= 0.4:
            candidates.append((value, t))
    count = 2 if meter == 3 else (4 if texture["density"] >= 4 else 2)
    return sorted(t for _, t in sorted(candidates, reverse=True)[:count])


def keyboard(line, inner, player, ability, width, accents):
    """Fit an inner part above the bass within one hand, preserving its rhythm."""
    low, high = player.limits(ability)
    out = []
    for t, d, p in line:
        # Keep close thirds out of the bottom octave of the hand.
        if (
            p < 40
            and p + 12 <= high
            and any(
                a < t + d and a + n > t and 3 <= (q - p) % 12 < 6 for a, n, q in inner
            )
        ):
            p += 12
        # Split a held bass only where a second note enters or releases.
        changes = {t, t + d}
        events = []
        for a, n, q in inner:
            if a >= t + d or a + n <= t:
                continue
            candidates = [
                r
                for r in range(max(low, p + 3), min(high, p + 10) + 1)
                if (r - q) % 12 == 0
            ]
            if not candidates:
                continue
            start = max(t, a)
            end = min(t + d, a + n)
            if end - start < 2:
                continue
            changes.update((start, end))
            events.append((start, end, candidates[0]))
        # Preserve the pulse when there is no playable inner note on a long bass.
        if not events and d >= width:
            changes.update(a for a in accents if t + DIV <= a <= t + d - DIV)
        points = sorted(changes)
        for a, b in itertools.pairwise(points):
            out.append([a, b - a, p])
            for u, v, q in events:
                if u <= a < v:
                    out.append([a, b - a, q])
                    break
    return out


def source_parts(sheet, layout, step, register):
    """Assign source spans before filling empty bars from the chord progression."""
    level = layout["ability"]
    width = sheet["meter"] * DIV
    bars = sheet["bars"]
    bass = material(sheet, "bass", step)
    inner = material(sheet, "response", step)
    sections = layout["sections"]
    start = 0
    targets = []
    for i in range(len(bars)):
        if start + 1 < len(sections) and sections[start + 1]["bar"] <= i + 1:
            start += 1
        roles = sections[start]["roles"]
        targets.append(
            {
                role: k
                for k, role in roles.items()
                if role in ("bass", "inner", "keyboard")
            }
        )
    selected = {}
    for line, role in ((bass, "bass"), (inner, "inner")):
        for t, d, p in line:
            i = t // width
            key = targets[i].get(role)
            if role == "bass" and targets[i].get("keyboard") == "lh":
                key = "lh"
            if key is None:
                continue
            for bar in range(i + 1, (t + d - 1) // width + 1):
                if key not in targets[bar].values():
                    d = bar * width - t
                    break
            selected.setdefault(key, []).append((t, d, p))
    for key, line in selected.items():
        notes = register(line, PARTS[key], level)
        if key == "lh" and level != "beginner":
            accents = [
                i * width + t
                for i, b in enumerate(bars)
                for t in pulse_ticks(b, sheet["meter"], step)
            ]
            notes = keyboard(notes, inner, PARTS[key], level, width, accents)
        selected[key] = notes
    return selected


def beat_durations(bpm, sheet):
    """Keep the performance pulse, limiting tracker outliers and respecting tempo caps."""
    nominal = 60.0 / bpm
    beats = sheet.get("beats")
    sheet_bpm = sheet.get("bpm")
    if (
        not isinstance(beats, list)
        or len(beats) != len(sheet["bars"]) * sheet["meter"] + 1
        or sheet_bpm is None
        or not math.isclose(float(sheet_bpm), bpm, rel_tol=1e-5, abs_tol=1e-5)
    ):
        return []

    spacings = [float(b) - float(a) for a, b in itertools.pairwise(beats)]
    if any(not math.isfinite(d) or d <= 0 for d in spacings):
        return []
    padded = [spacings[0], *spacings, spacings[-1]]
    filtered = [sorted(padded[i : i + 3])[1] for i in range(len(spacings))]
    durations = [
        min(1.35 * nominal, max(0.7 * nominal, 0.6 * actual + 0.4 * smooth))
        for actual, smooth in zip(spacings, filtered)
    ]
    return [round(d, 6) for d in durations]
