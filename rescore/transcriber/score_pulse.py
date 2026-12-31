"""Rank competing written pulses using orchestra-wide rhythm statistics."""

import numpy as np

from .evidence import tree_scores
from .score_clock import SCALES, beat_position, clusters

RATES = np.array([.25, 1/3, .5, 1, 2, 3, 4, 6, 8])


def features(times, pitch, weight, positions, sounding, bpm, scales):
    """Summarise metrical periodicity and intervals, independent of start phase.

    The same passage is described at several written scales. No titles, pitch
    sequences, movement identities, reference beats or instrumentation labels
    are used by the deployed estimator.
    """
    scales = np.asarray(scales)
    rates = np.outer(scales, RATES)
    base = np.asarray(positions)
    data = [(scales*bpm)[:, None]]
    if len(times) < 2:
        raise ValueError("Pulse estimation needs at least two attacks")
    # cap memory on long movements, spread samples across the recording
    ids = np.linspace(0, len(base)-1, min(len(base), 4096)).astype(int)
    phase = np.exp(2j*np.pi * rates[:, :, None] * base[ids])
    for w in (weight, weight * (pitch <= np.quantile(pitch, .28)), weight * sounding.clip(.08, 1)):
        w = w[ids]
        data.append(np.abs(phase @ w) / max(.01, w.sum()))
    # Start and end differences require no arbitrary choice of the downbeat.
    order = np.lexsort((times, pitch))
    gap = np.diff(positions[order])
    condition = (np.diff(pitch[order]) == 0) & (np.diff(times[order]) > .065)
    repeated = gap[condition]
    different = np.diff(positions)[np.diff(times) > .061]
    for g in (different, repeated, sounding):
        g = g[(g > .002) & (g < 24)]
        if not len(g):
            g = np.array([.5])
        take = g[np.linspace(0, len(g)-1, min(len(g), 2048)).astype(int)]
        lengths = scales[:,None]*take
        data.append(scales[:, None] * np.quantile(take, [.1,.25,.5,.75,.9]))
        data.append(np.column_stack([(lengths<=x).mean(1) for x in (.15,.3,.6,1.2,2.5)]))
        evidence = np.exp(-.5*((np.log2(lengths[:,None,:])-np.arange(-3,3)[:,None])/.18)**2)
        data.append(evidence.mean(2))
    return np.column_stack(data).astype(np.float32)


def from_events(notes, beats, scales=SCALES):
    t = np.array([n["start"] for n in notes])
    ends = np.array([n["end"] for n in notes])
    p = np.array([n["pitch"] for n in notes])
    w = np.array([n["odds"] for n in notes])
    q = beat_position(t, beats)
    length = beat_position(ends, beats) - q
    bpm = 60 / np.median(np.diff(beats))
    return features(t, p, w, q, length, bpm, scales)


def distribution(notes, beats, params):
    """Average logits over sections so that a long recapitulation also votes."""
    t = np.array([n["start"] for n in notes])
    duration = max(.01, np.ptp(t))
    count = max(1, round(duration/32))
    ids = np.floor((t - t.min()) / duration * count).astype(int).clip(0, count-1)
    pieces = []
    for j in range(count):
        section = [notes[i] for i in np.flatnonzero(ids == j)]
        if len(section) >= 8:
            pieces.append(from_events(section, beats))
    if not pieces:
        return np.where(SCALES == 1, 1., 0.)
    s = tree_scores(np.vstack(pieces), params).reshape(-1, len(SCALES))
    logits = np.log(s.clip(1e-5)/np.maximum(1e-5, 1-s))
    score = np.median(logits, axis=0)
    prob = np.exp(score - score.max())
    return prob / prob.sum()
