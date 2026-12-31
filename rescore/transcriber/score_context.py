"""Noncausal, note-level timbre evidence from nearby players and melodic lines.

The provisional lines are assigned from the recording alone. Training and
decoding use the same neighbours, including weak, unmatched detections.
"""
from __future__ import annotations

import numpy as np
from scipy.special import expit


def relations(seconds, successor=None):
    """Return weighted neighbours and relative features within one recording.

    For each note, the first two columns trace the melody in both directions.
    The next four look further along that path. The last two indicate who else
    attacks in the same chord on either side of this note.
    """
    from .score_parts import successors

    start, end, pitch, odds = np.asarray(seconds, float).T
    n = len(start)
    idx = np.arange(n)
    if successor is None:
        successor = successors(start, end, pitch)
    prior = np.full(n, -1, dtype=int)
    mask = successor >= 0
    prior[successor[mask]] = idx[mask]
    lookup = np.zeros((n, 8), dtype=int)
    weights = np.zeros((n, 8), dtype=np.float32)
    hints = []
    for direction, link in enumerate((prior, successor)):
        to = np.maximum(link, 0)
        before, after = (idx, to) if direction else (to, idx)
        valid = link >= 0
        gap = start[after] - end[before]
        leap = pitch[after] - pitch[before]
        strength = valid * np.exp(-.065 * abs(leap) - .9 * abs(gap)) * (.6 + .4 * odds[to])
        hints.extend((valid, leap.clip(-12, 12) * valid / 6,
                      gap.clip(-1, 1) * valid, strength,
                      (start[after]-start[before]).clip(0, 2)*valid))
        # A broken chain stays broken, even with missing values at the edges.
        cursor = idx
        trust = np.ones(n)
        for hop in range(3):
            trust *= strength[cursor]
            cursor = to[cursor]
            col = direction + 2 * hop
            lookup[:, col] = cursor
            weights[:, col] = trust

    # Compare instruments inside the same rolled chord. Limit the time span
    # against the first note, so a rapid run cannot form one big cluster.
    order = np.argsort(start, kind="stable")
    cluster = np.zeros(n, int)
    anchor = -np.inf
    chord = -1
    for i in order:
        if start[i] > anchor + .055:
            anchor = start[i]
            chord += 1
        cluster[i] = chord
    ranks = np.lexsort((pitch, cluster))
    lo, hi = ranks[:-1], ranks[1:]
    same = cluster[lo] == cluster[hi]
    lo, hi = lo[same], hi[same]
    for col, (src, dest) in enumerate(((hi, lo), (lo, hi)), 6):
        lookup[src, col] = dest
        weights[src, col] = .6 + .4 * odds[dest]
        interval = np.zeros(n)
        interval[src] = np.abs(pitch[src] - pitch[dest])
        hints.extend((weights[:, col], np.minimum(2., interval / 12), interval == 12))
    hints.extend((odds, np.log1p(np.maximum(0, end - start)*4)))
    return lookup, weights, np.column_stack(hints).astype(np.float32)


def predict(x, model, graph):
    """Portable inference for the shared, bidirectional instrument network."""
    if model["g_w0"].ndim == 3:
        # Multiple fits share the acoustic normalisation and the path cover.
        estimates = []
        for k in range(len(model["g_w0"])):
            member = {name: v[k] if name.startswith("g_") else v
                      for name, v in model.items()}
            estimates.append(predict(x, member, graph))
        return np.mean(estimates, axis=0)

    def layer(v, i, last=False):
        z = v @ model[f"g_w{i}"] + model[f"g_b{i}"]
        return z if last else z * expit(z)

    ids, weights, hints = graph
    z = ((x-model["mean"])/model["std"]).clip(-6, 6)
    h = layer(layer(z, 0), 1)
    out = []
    for start in range(0, len(x), 4096):
        sl = slice(start, start+4096)
        messages = h[ids[sl]] * weights[sl, :, None]
        block = np.column_stack((h[sl], messages[:, :2].mean(1),
                                 messages[:, 2:6].mean(1), messages[:, 6:].mean(1), hints[sl]))
        out.append(expit(layer(layer(block, 2), 3, last=True)))
    if not out:
        return np.empty((0, len(model["g_b3"])), dtype=np.float32)
    return np.vstack(out)
