"""Follow players through a pool of notes: which notes belong to the same line?"""

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import linear_sum_assignment


@dataclass
class Costs:
    leap: float = 0.10  # Per semitone from the line's previous note
    home: float = 0.09  # Per semitone from where the line usually plays
    overlap: float = 1.6  # Taking a note while the previous one still sounds
    cross: float = 0.5  # Ending up above a line that normally plays higher
    idle: float = 0.08  # Per second since the line last played, capped
    skip: float = 9.0  # Leaving a note without a line


@dataclass
class Track:
    home: float
    notes: list = field(default_factory=list)
    last: float | None = None
    end: float = -1.0
    start: float = -1.0


def clusters(notes, gap=0.04):
    """Indices of notes that start together, in time order."""
    order = sorted(range(len(notes)), key=lambda i: (notes[i][0], -notes[i][2]))
    group = []
    for i in order:
        if group and notes[i][0] - notes[group[0]][0] > gap:
            yield group
            group = []
        group.append(i)
    if group:
        yield group


def polyphony(notes, step=0.05):
    """Number of notes sounding at once, sampled where anything sounds."""
    if not notes:
        return np.zeros(1, int)
    count = np.zeros(int(max(n[1] for n in notes) / step) + 2, int)
    for start, end, *_ in notes:
        # Drop the tail so that legato neighbours do not count as a chord.
        a = int(start / step)
        count[a : max(a + 1, int((end - 0.06) / step))] += 1
    return count[count > 0]


def how_many(notes, share=0.12, limit=6):
    """Smallest number of lines that leaves only `share` of the time crowded."""
    sounding = polyphony(notes)
    for k in range(1, limit):
        if (sounding > k).mean() <= share:
            return k
    return limit


def homes(notes, k):
    """Typical pitch per line, from moments when exactly k notes sound together."""
    chords = [
        sorted((notes[i][2] for i in g), reverse=True)
        for g in clusters(notes)
        if len(g) == k
    ]
    if len(chords) >= 4:
        return np.median(chords, axis=0)
    pitches = np.array([n[2] for n in notes])
    return np.quantile(pitches, 1 - (np.arange(k) + 0.5) / k)


def split(notes, k, costs=None, rounds=3, start=None):
    """Assign (start, end, pitch, ...) notes to k lines. Returns a line per note.

    Each round re-estimates where the lines usually play from the round before.
    """
    costs = costs or Costs()
    if not notes:
        return np.zeros(0, int)
    home = np.array(homes(notes, k) if start is None else start, float)
    owner = np.zeros(len(notes), int)
    for _ in range(rounds):
        owner = _pass(notes, home, costs)
        moved = home.copy()
        for j in range(k):
            mine = [notes[i][2] for i in np.flatnonzero(owner == j)]
            if len(mine) > 3:
                moved[j] = np.mean(mine)
        if np.allclose(moved, home, atol=0.25):
            break
        home = moved
    return owner


def _pass(notes, home, c):
    tracks = [Track(h) for h in home]
    owner = np.full(len(notes), -1)
    rank = np.argsort(np.argsort(-home))
    for group in clusters(notes):
        cost = np.zeros((len(group), len(tracks)))
        for a, i in enumerate(group):
            start, _, pitch = notes[i][:3]
            place = rank[np.abs(home - pitch).argmin()]
            for j, t in enumerate(tracks):
                v = c.home * abs(pitch - t.home) + c.cross * 0.1 * abs(rank[j] - place)
                if t.last is not None:
                    recent = np.exp(-max(0.0, start - t.end) / 2)
                    v += c.leap * abs(pitch - t.last) * recent
                    v += c.idle * min(start - t.end, 4.0) if start > t.end else 0
                    left = t.end - start
                    if left > 0.06:
                        v += c.overlap * min(1.0, left / max(0.1, t.end - t.start))
                cost[a, j] = v
        extra = np.full((len(group), len(group)), c.skip)
        rows, cols = linear_sum_assignment(np.concatenate([cost, extra], 1))
        for a, j in zip(rows, cols, strict=True):
            i = group[a]
            if j >= len(tracks):
                # More notes than players: join the nearest line as a chord note.
                owner[i] = cost[a].argmin()
                continue
            owner[i] = j
            t = tracks[j]
            t.start, t.end, t.last = notes[i][0], notes[i][1], notes[i][2]
    return owner
