"""Infer a harmonic progression from all the voices on a beat grid."""

import numpy as np

from .lead_sheet import CHORDS, DIV, _chroma

STATES = [(r, q) for r in range(12) for q in CHORDS]
ROOTS = np.array([r for r, _ in STATES])
TONES = np.array([np.isin((np.arange(12) - r) % 12, CHORDS[q]) for r, q in STATES])


def progression(sheet, strength, bass_line, neighbours, similarity):
    meter = sheet["meter"]
    count = len(strength) // DIV
    power = np.maximum(strength - 0.19, 0) ** 1.55
    chroma = _chroma(power).reshape(count, DIV, 12).sum(axis=1)
    chroma /= np.maximum(chroma.sum(axis=1, keepdims=True), 0.08)
    # Similar passages lend support to weak beats, without replacing local evidence.
    mix = 0.18 * similarity[:, None]
    chroma = (1 - mix) * chroma + mix * chroma[neighbours]
    bass = np.zeros((len(strength), 12))
    for start, dur, pitch in bass_line:
        bass[start : start + dur, pitch % 12] = 1
    bass = bass.reshape(count, DIV, 12).mean(axis=1)
    signatures = np.full(count, sheet["fifths"])
    for change in sheet["changes"]:
        signatures[(change["bar"] - 1) * meter :] = change["fifths"]
    outside = ~np.isin(
        (np.arange(12) - 7 * signatures[:, None]) % 12, [0, 2, 4, 5, 7, 9, 11]
    )
    scores = (
        chroma @ TONES.T
        + 0.14 * chroma[:, ROOTS]
        + 0.22 * bass[:, ROOTS]
        + 0.11 * (bass @ TONES.T)
        - 0.045 * (outside.astype(float) @ TONES.T)
        - 0.135 * (TONES.sum(axis=1) == 4)
        - np.array([0.08 if q in ("sus4", "dim") else 0 for _, q in STATES])
    )
    # Give the first reading (including any model proposal) a small vote.
    for i, bar in enumerate(sheet["bars"]):
        for j in range(meter):
            _, r, q, _ = next(c for c in reversed(bar["chords"]) if c[0] <= j * DIV)
            scores[i * meter + j, STATES.index((r, q))] += 0.11
    # Changing harmony costs less at the barline, along fifths or when
    # adjacent chords retain common tones. A persistent chord has zero cost.
    interval = (ROOTS[None, :] - ROOTS[:, None]) % 12
    shared = TONES.astype(float) @ TONES.T
    movement = 0.13 - 0.07 * np.isin(interval, [5, 7]) - 0.033 * shared
    best = scores[0]
    back = []
    for i in range(1, count):
        change = (
            0.11 if i % meter == 0 else 0.19 if i % meter == 2 and meter == 4 else 0.31
        )
        penalty = movement + change
        np.fill_diagonal(penalty, 0)
        choices = best[:, None] - penalty
        back.append(choices.argmax(axis=0))
        best = choices.max(axis=0) + scores[i]
    path = [best.argmax()]
    for link in reversed(back):
        path.append(link[path[-1]])
    path.reverse()
    for i, bar in enumerate(sheet["bars"]):
        changes = []
        for j in range(meter):
            beat = i * meter + j
            state = path[beat]
            root, name = STATES[state]
            foot = int(bass[beat].argmax())
            if not TONES[state, foot] or bass[beat, foot] < 0.75:
                foot = root
            # A moving bass within a chord belongs in the part itself.
            if not changes or changes[-1][1:3] != [root, name]:
                changes.append([j * DIV, root, name, foot])
        bar["chords"] = changes
    return TONES[path].repeat(DIV, axis=0)
