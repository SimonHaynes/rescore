"""Compare lead-sheet predictions with pitches measured in the recording."""

from bisect import bisect_right

import numpy as np

from ..score.sheet import CHORDS, DIV


def _chord(label):
    """Map supported Harte chord labels to a triad or seventh and its bass."""
    root, _, kind = label.partition(":")
    quality, _, inversion = kind.partition("/")
    if not root or root[0] not in "ABCDEFG" or quality not in CHORDS:
        return None
    pitch = (
        {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}[root[0]]
        + root.count("#")
        - root.count("b")
    ) % 12
    interval = {"3": 4, "b3": 3, "5": 7, "b5": 6, "b7": 10, "7": 11}.get(inversion, 0)
    return (pitch, quality, (pitch + interval) % 12)


def _align(events, edges, evidence):
    """Anchor symbolic beats to measured beats while allowing skipped beats.

    Choose the monotone path which best matches time and pitch support. Staying
    on consecutive beats has a lower cost than inserting or dropping one.
    """
    times = np.array(
        sorted(
            {
                e["time"]
                for e in events
                if "rhythm" in e["values"]
                and edges[0] - 0.1 <= e["time"] <= edges[-1] + 0.1
            }
        )
    )
    raw = np.interp(times, edges, np.arange(len(edges)))
    if len(times) < 4 or not 0.72 <= np.median(np.diff(raw)) <= 1.35:
        return lambda t: np.interp(t, edges, np.arange(len(edges)))
    # Match each model beat against nearby real beats using the notes heard
    # in each sixteenth. Avoid quadratic memory on long tracks.
    symbolic = np.zeros((len(times), DIV), int)
    for e in events:
        for n in e["values"].get("melody", []):
            a, b = np.rint(
                np.interp(
                    [e["time"], n["end_time"]], times, np.arange(len(times)) * DIV
                )
            ).astype(int)
            symbolic.reshape(-1)[a:b] = n["pitch"]
    candidates = np.clip(
        raw.round().astype(int)[:, None] + np.arange(-2, 3), 0, len(edges) - 1
    )
    cost = 0.17 * (candidates - raw[:, None]) ** 2
    for d in range(DIV):
        p = symbolic[:, d]
        ids = (DIV * candidates + d).clip(max=len(evidence) - 1)
        cost -= 0.25 * evidence[ids, p[:, None]] * (p[:, None] > 0)
    scores = cost[0]
    back = []
    for i in range(1, len(raw)):
        step = candidates[i, None, :] - candidates[i - 1, :, None]
        preferred = (
            max(1, round(raw[i] - raw[i - 1])) if raw[i] - raw[i - 1] > 1.65 else 1
        )
        transition = 0.72 * abs(step - preferred)
        transition[step < 0] = np.inf
        paths = scores[:, None] + transition
        scores = paths.min(axis=0) + cost[i]
        back.append(paths.argmin(axis=0))
    path = [scores.argmin()]
    for link in reversed(back):
        path.append(link[path[-1]])
    aligned = candidates[np.arange(len(times)), path[::-1]]

    def project(seconds):
        if times[0] <= seconds <= times[-1]:
            return np.interp(seconds, times, aligned)
        beat = np.interp(seconds, edges, np.arange(len(edges)))
        return min(beat, aligned[0]) if seconds < times[0] else max(beat, aligned[-1])

    return project


def _line_on_grid(events, edges, evidence):
    """Project recorded seconds onto independent beats. Preserve repeated attacks."""
    map_beat = _align(events, edges, evidence)
    ticks = np.arange(len(edges)) * DIV

    def tick(seconds):
        return round(map_beat(seconds) * DIV)

    length = ticks[-1]
    pitches = np.zeros((2, length), int)
    starts = np.zeros_like(pitches, bool)
    chords = []
    beats = []
    sections = []
    for event in events:
        a = tick(event["time"])
        values = event["values"]
        if "rhythm" in values:
            beat = float(np.interp(event["time"], edges, np.arange(len(edges))))
            if 0 < beat < len(edges) - 1:
                beats.append((a, abs(beat - round(beat))))
        if "chord" in values:
            chords.append((round(a / DIV) * DIV, _chord(values["chord"])))
        if "structure" in values:
            sections.append([a, values["structure"]])
        for note in values.get("melody", []):
            b = tick(note["end_time"])
            if b <= a:
                continue
            track = note["track"]
            pitches[track, a:b] = note["pitch"]
            starts[track, a] = True
    # Give a vocal priority over an instrumental countermelody only while it sings.
    vocal = pitches[0] > 0
    return (
        np.where(vocal, pitches[0], pitches[1]),
        np.where(vocal, starts[0], starts[1]),
        beats,
        chords,
        sections,
    )


def _events(pitches, starts):
    out = []
    for t, p in enumerate(pitches):
        if not p:
            continue
        if t and p == pitches[t - 1] and not starts[t]:
            out[-1][1] += 1
        else:
            out.append([t, 1, int(p)])
    return out


def _harmony(bar, offset, width, chords, power):
    """Accept model harmony only if the local pitch classes support it."""
    times = [c[0] for c in chords]
    original = [(at, tuple(ch)) for at, *ch in bar["chords"]]
    changes = []
    for at in range(0, width, DIV):
        local = next(ch for t, ch in reversed(original) if t <= at)
        pos = bisect_right(times, offset + at) - 1
        candidate = chords[pos][1] if pos >= 0 else None
        if candidate and candidate != local:
            weights = power[offset + at : offset + at + DIV].sum(axis=0)

            def support(harmony, weights=weights):
                root, name, _ = harmony
                return (
                    sum(weights[(root + interval) % 12] for interval in CHORDS[name])
                    - 0.09 * len(CHORDS[name]) * weights.sum()
                )

            if candidate[:2] == local[:2]:
                # Keep the independent bass estimate when only the inversion differs.
                pass
            elif (
                support(candidate) >= support(local) - 0.06 * weights.sum()
                and weights.sum() > 0
            ):
                local = candidate
        if not changes or tuple(changes[-1][1:]) != local:
            changes.append([at, *local])
    return changes


def combine(sheet, events, strength, harmonics):
    """Select bar-level alternatives, retaining the evidence for agent review."""
    if not events:
        raise ValueError("No timed events in recognition file")
    for event in events:
        for note in event["values"].get("melody", []):
            if (
                note["track"] not in (0, 1)
                or not 1 <= note["pitch"] < strength.shape[1]
            ):
                raise ValueError("Unsupported melody track or pitch")
    width = sheet["meter"] * DIV
    base = np.zeros(len(strength), int)
    attacks = np.zeros(len(strength), bool)
    for i, bar in enumerate(sheet["bars"]):
        for a, d, p in bar["melody"]:
            t = i * width + a
            base[t : t + d] = p
            attacks[t] = True

    # Use the strongest matching register but prefer the literal octave.
    evidence = 0.55 * harmonics + 0.45 * np.maximum(strength - 0.14, 0) / 0.6
    evidence /= np.maximum(evidence.max(axis=1, keepdims=True), 0.1)
    power = np.maximum(strength - 0.19, 0) ** 1.55
    chroma = np.stack([power[:, i::12].sum(axis=1) for i in range(12)], axis=1)
    direct = evidence.copy()
    evidence[:, 12:] = np.maximum(evidence[:, 12:], 0.78 * direct[:, :-12])
    evidence[:, :-12] = np.maximum(evidence[:, :-12], 0.78 * direct[:, 12:])
    model, onsets, beats, chords, sections = _line_on_grid(
        events, sheet["beats"], evidence
    )
    # Normalisation can make a whole band of hiss look like strong pitch
    # evidence. Require a second cue before accepting a tune over that band.
    broadband = (harmonics[:, 72:96] > 0.62).sum(axis=1) >= 10
    noise = broadband & (strength[:, 48:].max(axis=1) < 0.17)
    unsupported = noise & (model >= 48)
    model[unsupported] = 0
    chosen = base.copy()
    chosen_attacks = attacks.copy()
    alternative = "orchestral" if "detected_parts" in sheet else "hybrid"
    decisions = []
    for i, bar in enumerate(sheet["bars"]):
        start = i * width
        stop = start + width
        pitches = model[start:stop]
        active = np.flatnonzero(pitches)
        errors = [e for t, e in beats if start <= t < stop]
        drift = bool(errors and np.median(errors) > 0.19)
        reasons = []
        if drift:
            reasons.append("beat disagreement")
        if unsupported[start:stop].any():
            reasons.append("broadband noise")
        agreement = None
        support = None
        use = False
        if active.size:
            support = float(evidence[start + active, pitches[active]].mean())
            predicted = base[start + active]
            agreement = float(
                np.mean((predicted != 0) & ((predicted - pitches[active]) % 12 == 0))
            )
            if agreement < 0.5:
                reasons.append("different melodic lines")
            use = support >= (0.54 if drift else 0.31) and bar["energy"] >= 0.04
            if not use:
                reasons.append("weak pitch support")
            if active.size == 1 and np.count_nonzero(base[start:stop]) >= 2 * DIV:
                reasons.append("isolated sixteenth against sustained line")
                use = False
        elif base[start:stop].any():
            reasons.append("no model melody")
        if use:
            chosen[start:stop] = pitches
            chosen_attacks[start:stop] = onsets[start:stop]
            if not drift:
                bar["chords"] = _harmony(bar, start, width, chords, chroma)
        decisions.append(
            {
                "bar": i + 1,
                "source": "sheetsage2" if use else alternative,
                "support": round(support, 2) if support is not None else None,
                "agreement": round(agreement, 2) if agreement is not None else None,
                "flags": reasons,
                "alternative": _events(
                    base[start:stop] if use else pitches,
                    attacks[start:stop] if use else onsets[start:stop],
                ),
            }
        )
        bar["melody"] = []
    notes = _events(chosen, chosen_attacks)
    for t, d, p in notes:
        sheet["bars"][t // width]["melody"].append([t % width, d, p])
    sheet["detection"] = {"sections": sections, "decisions": decisions}
    return notes
