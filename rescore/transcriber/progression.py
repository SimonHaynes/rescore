"""How chords follow one another, combined with what the recording suggests.

Moves are learned relative to the key signature. The key itself is hidden, so
inference sums over twelve signatures and lets the music modulate.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .chords import NAMES, STATES, N

WEIGHTS = Path("data/progression.npz")
QUALITY = np.r_[np.repeat(np.arange(len(NAMES)), 12), len(NAMES)]
ROOT = np.r_[np.tile(np.arange(12), len(NAMES)), 0]


def tonic(fifths):
    """Major tonic of a key signature. Relative minors share it."""
    return 7 * fifths % 12


def transpose(states, shift):
    """Move chord indices by semitones. "No chord" stays where it is."""
    states = np.asarray(states)
    moved = states // 12 * 12 + (states % 12 + shift) % 12
    return np.where(states < N, moved, states)


@dataclass
class Progression:
    start: np.ndarray  # [state], relative to the signature
    move: np.ndarray  # [from, to], given that the chord changes
    change: np.ndarray  # [from, downbeat], chance that the chord changes
    # Chosen on development pieces
    weight: float = 0.6
    trust: float = 1.0
    share: float = 0.0  # Say of this model against the reader, from 0 to 1

    def save(self, path):
        np.savez(path, **vars(self))


def load(path=WEIGHTS):
    with np.load(path, allow_pickle=False) as f:
        return Progression(**{k: f[k] if f[k].ndim else float(f[k]) for k in f.files})


def fit(sequences, backoff=40.0):
    """Count moves in (chords, downbeats, signature tonic per beat) sequences.

    Rare moves borrow from the same root motion in any key, then from how common
    the arriving chord is.
    """
    move = np.zeros((STATES, STATES))
    start = np.ones(STATES)
    held = np.zeros((STATES, 2, 2))
    for chords, downs, tonics in sequences:
        chords = transpose(chords, -np.asarray(tonics))
        # A new signature shifts the reference, so skip the beats that straddle it.
        same = np.diff(tonics) == 0
        a, b = chords[:-1][same], chords[1:][same]
        d = np.asarray(downs[1:]).astype(int)[same]
        np.add.at(held, (a, d, (a != b).astype(int)), 1)
        np.add.at(move, (a[a != b], b[a != b]), 1)
        np.add.at(start, chords, 1)
    start /= start.sum()
    # Moves described by both qualities and the interval between roots.
    sizes = (len(NAMES) + 1, 12, len(NAMES) + 1)
    interval = (ROOT[None] - ROOT[:, None]) % 12
    edge = (QUALITY[:, None] == len(NAMES)) | (QUALITY[None] == len(NAMES))
    interval = np.where(edge, 0, interval)
    index = np.broadcast_arrays(QUALITY[:, None], interval, QUALITY[None])
    free = np.zeros(sizes)
    np.add.at(free, tuple(index), move)
    general = free[tuple(index)] + backoff * start[None]
    np.fill_diagonal(general, 0)
    general /= general.sum(1, keepdims=True)
    full = move + backoff * general
    np.fill_diagonal(full, 0)
    full /= full.sum(1, keepdims=True)
    # Smooth change rates towards the average for that beat position.
    average = held.sum(0) / held.sum((0, 2))[:, None]
    change = (held[:, :, 1] + 20 * average[None, :, 1]) / (held.sum(2) + 20)
    return Progression(start, full, change)


def _matrices(model, weight):
    """Beat-to-beat transitions for weak beats and downbeats, flattened by weight."""
    out = []
    for d in (0, 1):
        m = model.change[:, d, None] * model.move
        m[np.diag_indices(STATES)] = 1 - model.change[:, d]
        m = m**weight
        out.append(m / m.sum(1, keepdims=True))
    return out


def combine(model, evidence, downbeat, *, weight=1.0, trust=1.0, modulate=0.002):
    """Posterior over chords, and over signature tonics, for every beat.

    `evidence` is P(chord | sound). Dividing by how common each chord is keeps the
    prior from counting twice, since the reader has already absorbed it.
    """
    evidence = np.asarray(evidence, float)
    count = len(evidence)
    common = np.array([model.start[transpose(np.arange(STATES), -k)] for k in range(12)])
    average = common.mean(0)
    average /= average.sum()
    like = (np.maximum(evidence, 1e-6) / average) ** trust
    like /= like.max(1, keepdims=True)
    # Work relative to each tonic: column s of key k is the absolute chord s + k.
    shift = np.array([transpose(np.arange(STATES), k) for k in range(12)])
    seen = like[:, shift]  # [beat, key, relative chord]
    steps = _matrices(model, weight)
    distance = np.minimum(np.arange(12) * 7 % 12, -np.arange(12) * 7 % 12)
    row = np.where(distance == 0, 0.0, 0.35 ** (distance - 1.0))
    row = modulate * row / row.sum()
    row[0] = 1 - modulate
    keys = np.array([np.roll(row, k) for k in range(12)])
    back_shift = np.array([transpose(np.arange(STATES), -k) for k in range(12)])
    rows = np.arange(12)[:, None]

    def rekey(x):
        """Hand probability between keys while the sounding chord stays the same."""
        return (keys @ x[rows, back_shift])[rows, shift]

    forward = np.zeros((count, 12, STATES))
    forward[0] = model.start / 12 * seen[0]
    forward[0] /= forward[0].sum()
    for t in range(1, count):
        step = steps[int(downbeat[t] > 0)]
        forward[t] = rekey(forward[t - 1]) @ step * seen[t]
        forward[t] /= forward[t].sum()
    behind = np.ones((12, STATES))
    total = np.zeros((count, STATES))
    tonics = np.zeros((count, 12))
    for t in range(count - 1, -1, -1):
        joint = forward[t] * behind
        joint /= joint.sum()
        np.add.at(total[t], shift.ravel(), joint.ravel())
        tonics[t] = joint.sum(1)
        if t:
            step = steps[int(downbeat[t] > 0)]
            behind = rekey((seen[t] * behind) @ step.T)
            behind /= behind.max()
    return total, tonics


def second_opinion(model, features, downbeat, *, weight=None, trust=None):
    """Chords from progressions plus each beat's own sound, without the reader.

    The reader already uses neighbouring beats. Starting from single beats keeps
    that context from being counted twice.
    """
    from .chords import match

    trust = model.trust if trust is None else trust
    local = np.exp(8.0 * trust * (match(features) - match(features).max(1)[:, None]))
    average = np.mean(
        [model.start[transpose(np.arange(STATES), -k)] for k in range(12)], axis=0
    )
    # combine() divides by this average, which plain sound never contained.
    evidence = local * average
    evidence /= evidence.sum(1, keepdims=True)
    weight = model.weight if weight is None else weight
    return combine(model, evidence, downbeat, weight=weight)


def blend(read, moved, share):
    """Weighted geometric mean of the two opinions, renormalised per beat."""
    mixed = np.maximum(read, 1e-7) ** (1 - share) * np.maximum(moved, 1e-7) ** share
    return mixed / mixed.sum(1, keepdims=True)


def next_chord(model, chords, downs, tonic_pc):
    """Probability given to each written chord by the one before it, in one key."""
    chords = transpose(chords, -tonic_pc)
    steps = _matrices(model, 1.0)
    return np.array(
        [
            steps[int(d > 0)][a, b]
            for a, b, d in zip(chords[:-1], chords[1:], downs[1:], strict=True)
        ]
    )
