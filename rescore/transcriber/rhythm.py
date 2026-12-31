"""Whole-note decoding with a metrical duration model fitted to one part."""

import numpy as np

from ..score.sheet import DIV

# Beyond this span a note can continue without an attack, including across bars.
MAX_SPAN = 32


def duration_costs(seeds, width):
    """Smoothed negative log probabilities of duration given onset within a bar.

    Back off to the distribution across this voice and a general prior for short
    recordings. Leave all sixteenth multiples possible, including syncopations.
    """
    ds = np.arange(1, MAX_SPAN + 1)
    prior = np.full(len(ds), 0.004)
    for length, weight in {
        1: 0.09,
        2: 0.27,
        3: 0.07,
        4: 0.32,
        6: 0.07,
        8: 0.11,
        12: 0.045,
        16: 0.04,
        24: 0.02,
        32: 0.01,
    }.items():
        prior[length - 1] = weight
    counts = np.zeros((width, len(ds)))
    for t, d, _ in seeds:
        counts[t % width, min(d, MAX_SPAN) - 1] += 1
    overall = counts.sum(axis=0) + 24 * prior
    # Very common values should not exclude an occasional different figure.
    pooled = 0.6 * overall / overall.sum() + 0.4 * prior / prior.sum()
    prob = counts + 12 * pooled
    prob /= prob.sum(axis=1, keepdims=True)
    cost = -0.095 * np.log(prob / prob.max(axis=1, keepdims=True))
    # Long sustained notes should not be split just because they are rare.
    return cost * np.minimum(1, 6 / ds) + 0.16 * ((ds > 8) & (ds % 2 == 1))


def decode_line(emission, onsets, seeds, width, timbre=None, *, bass=False):
    """Semi-Markov Viterbi over (end time, pitch), including silence as pitch 0.

    Factor the predecessor search out of the segment search. Incoming[a,p]
    contains the best score for beginning p at a, before hearing the note.
    """
    n, size = emission.shape
    # Exclude states with no acoustic evidence anywhere in this recording.
    ids = np.flatnonzero((emission.max(axis=0) > 0) | (np.arange(size) == 0))
    evidence = emission[:, ids]
    attacks = onsets[:, ids]
    cost = duration_costs(seeds, width)
    steps = abs(ids[:, None] - ids)
    motion = 0.14 + (0.019 if bass else 0.032) * np.minimum(steps, 24)
    # Alternating dominance of octave doublings can mimic rapid octave leaps.
    motion += (0.31 if bass else 0.19) * (steps == 12)
    motion[0, :] = motion[:, 0] = 0.32
    diagonal = np.diag_indices(len(ids))
    prefixes = np.vstack((np.zeros(len(ids)), evidence.cumsum(axis=0)))
    incoming = np.zeros_like(evidence)
    previous = np.zeros_like(evidence, dtype=int)
    spans = np.zeros_like(previous)
    continued = np.zeros_like(previous, dtype=bool)
    if timbre is not None:
        timbre = timbre[:, ids]
    for end in range(1, n + 1):
        ds = np.arange(1, min(end, MAX_SPAN) + 1)
        starts = end - ds
        options = incoming[starts] + prefixes[end] - prefixes[starts]
        options[:, 1:] -= cost[starts % width, ds - 1, None]
        spans[end - 1] = options.argmax(axis=0) + 1
        best = options.max(axis=0)
        if end == n:
            break
        paths = best[:, None] - motion
        if timbre is not None:
            # Compare the partials on the two sides of this proposed handoff.
            similarity = timbre[end - 1] @ timbre[end].T
            paths[1:, 1:] -= 0.24 * (1 - similarity[1:, 1:])
        # Require positive evidence of another attack to repeat the same note.
        repeat = attacks[end] >= 0.64
        carry = (spans[end - 1] == MAX_SPAN) & ~repeat
        paths[diagonal] = best - np.where(repeat, 0.14, np.where(carry, 0, np.inf))
        paths[0, 0] = best[0]
        previous[end] = paths.argmax(axis=0)
        continued[end] = carry & (previous[end] == np.arange(len(ids)))
        incoming[end] = paths.max(axis=0)
        # Weak subdivisions need more evidence, but a clear attack can win.
        offset = (0, 0.21, 0.055, 0.21)[end % DIV]
        incoming[end, 1:] += 0.38 * attacks[end, 1:] - offset
        incoming[end, continued[end]] = best[continued[end]]
    line = []
    state = best.argmax()
    end = n
    while end:
        start = end - int(spans[end - 1, state])
        if state:
            line.append([start, end - start, int(ids[state]), continued[start, state]])
        state = previous[start, state]
        end = start
    out = []
    for start, d, p, carry in reversed(line):
        if carry:
            out[-1][1] += d
        else:
            out.append([start, d, p])
    return out
