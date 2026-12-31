"""Weigh sound, harmony and musical expectation for every possible note.

Pass 1 uses the sound alone. Its notes suggest the chords and the lines, which in
turn say how expected each note is. Later passes add what this recording itself
has done elsewhere. A note is never proposed by expectation: every candidate was
heard by at least one listener.
"""

from pathlib import Path

import numpy as np

from . import chords, lines, nextnote, progression

WEIGHTS = Path("data/judge.npz")
DIV = 12
SOUND = [
    "heard", "named", "both", "label", "short", "low", "crowd", "octave", "twelfth",
    "again",
]  # fmt: skip
HARMONY = ["tone", "tone_heard", "chord_sure"]
LINE = ["expected", "expected_known"]
SONG = ["song", "song_known"]
STAGES = {
    "sound": SOUND,
    "chords": SOUND + HARMONY,
    "nextnote": SOUND + HARMONY + LINE,
    "song": SOUND + HARMONY + LINE + SONG,
}


def logit(p):
    p = np.clip(np.asarray(p, float), 0.002, 0.998)
    return np.log(p / (1 - p))


def sound(notes):
    """Evidence from the two listeners and from neighbouring candidates."""
    start = np.array([n["start"] for n in notes])
    end = np.array([n["end"] for n in notes])
    pitch = np.array([n["pitch"] for n in notes])
    heard = np.array([n["heard"] for n in notes])
    named = np.array([n["named"] for n in notes])
    label = np.array([n["label"] for n in notes])
    strength = np.maximum(heard, named)
    order = np.argsort(start)
    out = np.zeros((len(notes), len(SOUND)))
    out[:, 0] = np.where(heard > 0, logit(heard), -4)
    out[:, 1] = np.where(named > 0, logit(named), -4)
    out[:, 2] = (heard > 0) & (named > 0)
    out[:, 3] = label
    out[:, 4] = np.log(np.maximum(end - start, 0.03))
    out[:, 5] = np.maximum(48 - pitch, 0) / 12
    lo = np.searchsorted(start[order], start - 0.05)
    hi = np.searchsorted(start[order], start + 0.05, "right")
    for i in range(len(notes)):
        near = order[lo[i] : hi[i]]
        near = near[near != i]
        out[i, 6] = np.log1p(len(near))
        # Overtones: a stronger note an octave or a twelfth below is a warning.
        for column, gap in ((7, 12), (8, 19)):
            below = strength[near[pitch[near] == pitch[i] - gap]]
            out[i, column] = max(below.max(initial=0) - strength[i], 0)
    for p in np.unique(pitch):
        same = order[pitch[order] == p]
        since = np.diff(start[same], prepend=-9)
        out[same, 9] = np.exp(-since / 0.15)
    return out


def harmony(notes, odds, beats, meter, models):
    """Chord probabilities per beat, given the notes believed so far."""
    reader, moves = models
    beats = np.asarray(beats, float)
    weighted = [
        (n["start"], n["end"], n["pitch"], p)
        for n, p in zip(notes, odds, strict=True)
        if p > 0.15
    ]
    downbeat = (np.arange(len(beats) - 1) % meter == 0).astype(np.float32)
    features = chords.beat_features(weighted, beats)
    read = chords.posterior(reader, features, downbeat)
    if moves is None or not moves.share:
        return read
    moved, _ = progression.second_opinion(moves, features, downbeat)
    return progression.blend(read, moved, moves.share)


def harmony_features(notes, beats, chances):
    tones = chords.tone_probability(chances)
    beat = np.searchsorted(beats, [n["start"] + 0.03 for n in notes], "right") - 1
    beat = beat.clip(0, len(tones) - 1)
    tone = tones[beat, [n["pitch"] % 12 for n in notes]]
    sure = chances[beat].max(1)
    heard = np.array([max(n["heard"], n["named"]) for n in notes])
    # The product lets harmony matter less for notes that were clearly heard.
    return np.stack([tone * sure, tone * sure * heard, sure], 1), tones


def group(notes, odds, count, level=0.5):
    """Split each instrument's believed notes into lines. Others get line -1."""
    owner = np.full(len(notes), -1)
    names = sorted({n["instrument"] or "" for n in notes})
    at = 0
    for name in names:
        mine = [
            i
            for i, n in enumerate(notes)
            if (n["instrument"] or "") == name and odds[i] >= level
        ]
        if not mine:
            continue
        spans = [(notes[i]["start"], notes[i]["end"], notes[i]["pitch"]) for i in mine]
        k = count(name or None, spans)
        owner[mine] = lines.split(spans, k) + at
        at += k
    return owner


def as_line(notes, tones, meter):
    """Notes on the score clock. Requires `tick` and `stop` from extract.snap."""
    tops = {}
    for i, n in notes:
        old = tops.get(n["tick"])
        if old is None or n["pitch"] > old[1]["pitch"]:
            tops[n["tick"]] = (i, n)
    ticks = sorted(tops)
    kept = [tops[t] for t in ticks]
    onset = np.array(ticks) * 2
    room = np.diff(onset, append=onset[-1] + 384)
    length = np.array([2 * (n["stop"] - n["tick"]) for _, n in kept])
    length = np.clip(length, 3, room)
    width = 24 * meter
    beat = np.clip(onset // 24, 0, len(tones) - 1)
    program = next((n["program"] for _, n in kept if n["program"] is not None), 128)
    line = nextnote.Line(
        onset, length, np.array([n["pitch"] for _, n in kept]), onset % width,
        np.full(len(onset), width), tones[beat].astype(np.float32), program,
    )  # fmt: skip
    return [i for i, _ in kept], line


def expectation(notes, odds, owner, tones, meter, model, memory=None):
    """Log odds of each candidate's pitch against a flat guess, in its likeliest line.

    A candidate outside every line is tried in the slot of the next believed note
    of each line of its instrument.
    """
    surprise = np.zeros(len(notes))
    known = np.zeros(len(notes))
    flat = -np.log(nextnote.INTERVALS)
    tracks = []
    for k in range(owner.max(initial=-1) + 1):
        members = [(i, notes[i]) for i in np.flatnonzero(owner == k)]
        if len(members) < 4:
            continue
        index, line = as_line(members, tones, meter)
        result = nextnote.score(model, line, memory)
        surprise[index[1:]] = result["leap"][1:] - flat
        known[index[1:]] = 1
        tracks.append((index, line, result, notes[index[0]]["instrument"]))
    for i in np.flatnonzero(known == 0):
        n, best = notes[i], None
        for _, line, result, name in tracks:
            if name != n["instrument"]:
                continue
            at = np.searchsorted(line.onset, 2 * n["tick"])
            if not 0 < at < len(line.onset):
                continue
            leap = nextnote.interval_class(n["pitch"] - line.pitch[at - 1])
            value = result["leaps"][at, leap] - flat
            best = value if best is None else max(best, value)
        if best is not None:
            surprise[i], known[i] = best, 1
    return np.stack([surprise.clip(-4, 4), known], 1), tracks


def remember(tracks, odds, level=0.8):
    """Build a memory of the recording from its most trusted notes."""
    memory = nextnote.Memory()
    stored = 0
    for index, line, result, _ in tracks:
        trust = np.where(odds[index] >= level, odds[index], 0)
        memory.add(result["states"], line, trust)
        stored += int((trust > 0).sum())
    return memory.freeze() if stored >= 24 else None


def evidence(stage, notes, odds, beats, meter, count, models):
    """Everything a stage may look at, computed from the previous stage's odds."""
    table = sound(notes)
    if stage == "sound":
        return table
    chances = harmony(notes, odds, beats, meter, models["chords"])
    extra, tones = harmony_features(notes, beats, chances)
    table = np.hstack([table, extra])
    if stage == "chords":
        return table
    owner = group(notes, odds, count)
    model = models["nextnote"]
    first, tracks = expectation(notes, odds, owner, tones, meter, model)
    table = np.hstack([table, first])
    if stage == "nextnote":
        return table
    memory = remember(tracks, odds)
    if memory is None:
        return np.hstack([table, first])
    again, _ = expectation(notes, odds, owner, tones, meter, model, memory)
    return np.hstack([table, again])


def load_models():
    from . import progression as moves

    return {
        "chords": (chords.load(), moves.load()),
        "nextnote": nextnote.load(),
    }


def ready():
    return all(
        path.is_file()
        for path in (WEIGHTS, chords.WEIGHTS, progression.WEIGHTS, nextnote.WEIGHTS)
    )


def decide(judge, notes, beats, meter, count, models, stages=None):
    """Run the chosen stages in order. Returns odds per note and the last threshold."""
    odds = None
    stages = stages or [k for k in STAGES if f"{k}_threshold" in judge.tables]
    for stage in stages:
        odds = judge(stage, evidence(stage, notes, odds, beats, meter, count, models))
    return odds, judge.threshold(stages[-1])


class Judge:
    """One logistic model per stage, over standardised evidence."""

    def __init__(self, tables):
        self.tables = tables

    def __call__(self, stage, features):
        mean, scale, weights, bias = (
            self.tables[f"{stage}_{k}"] for k in ("mean", "scale", "weights", "bias")
        )
        return 1 / (1 + np.exp(-((features - mean) / scale @ weights + bias)))

    def threshold(self, stage):
        return float(self.tables[f"{stage}_threshold"])

    def save(self, path):
        np.savez(path, **self.tables)

    @classmethod
    def load(cls, path=WEIGHTS):
        with np.load(path, allow_pickle=False) as f:
            return cls({k: f[k] for k in f.files})
