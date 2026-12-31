"""Trainable timing and confidence corrections for a frozen neural transcriber."""

from pathlib import Path

import numpy as np
from scipy.ndimage import maximum_filter1d, uniform_filter1d

from .evidence import load as load_weights
from .evidence import periodicity, tree_scores
from .orchestral import STEP

WEIGHTS = Path("data/onset_fusion.npz")


def proposals(maps, x, *, window=7, minimum=0.023):
    """Combine two Dettato voices and collect pulse, pitch and acoustic evidence."""
    onset = np.maximum(maps[:, :, 0], maps[:, :, 3])
    active = np.maximum(maps[:, :, 1], maps[:, :, 4])
    off = np.maximum(maps[:, :, 2], maps[:, :, 5])
    onset = np.asarray(onset, np.float32)
    active = np.asarray(active, np.float32)
    off = np.asarray(off, np.float32)
    maxima = onset == maximum_filter1d(onset, window, axis=0)
    t, p = np.nonzero(
        maxima & (onset >= minimum) & (onset > np.pad(onset[:-1], ((1, 0), (0, 0))))
    )
    prob = onset[t, p]
    pulse = periodicity(t, p, prob, len(onset))
    broad = maximum_filter1d(onset, 5, axis=0)
    strength = onset.sum(1)
    mass = broad.sum(1)
    support = maximum_filter1d(active, 9, axis=0, origin=-3)
    before = uniform_filter1d(active, 5, axis=0, origin=2)
    after = uniform_filter1d(active, 5, axis=0, origin=-2)
    cols = [
        prob,
        p.astype(float),
        pulse,
        active[t, p],
        before[t, p],
        after[t, p],
        support[t, p],
        after[t, p] - before[t, p],
        mass[t],
        strength[t],
        active.sum(1)[t],
        off[t, p],
        maps[t, p, 0],
        maps[t, p, 3],
        maps[t, p, 4],
        prob / (mass[t] + 0.01),
    ]
    for s in [-19, -12, -7, -1, 1, 7, 12, 19]:
        q = (p + s).clip(0, 75)
        cols.extend([broad[t, q], active[t, q]])
    for s in [-6, -3, -1, 1, 3, 6, 11]:
        a = (t + s).clip(0, len(onset) - 1)
        cols.extend([onset[a, p], off[a, p], active[a, p], strength[a]])
    # Scale confidence by this recording's typical density, including silences.
    for period in [41, 201]:
        density = uniform_filter1d(mass, period)
        activity = uniform_filter1d(active.sum(1), period)
        cols.extend([density[t], activity[t], mass[t] / (density[t] + 0.05)])
    origin = np.rint(t * 0.02 / STEP).astype(int)
    for lag in [-4, -1, 1, 4, 8]:
        a = (origin + lag).clip(0, len(x) - 1)
        local = x[a, p].astype(np.float32)
        cols.extend(
            [
                local[:, 0],
                local[:, 1],
                local[:, 3],
                local[:, 4],
                local[:, 5],
                local[:, 6:9].mean(1),
                local[:, 9:14].mean(1),
                local[:, 14],
                local[:, 18],
                local[:, 20],
                local[:, 25],
            ]
        )
    return t, p, np.column_stack(cols).astype(np.float32)


def corrected(t, p, features, params, n):
    """Retain the most likely local start and collapse nearby same-pitch copies."""
    conf = tree_scores(features, params)
    # Ridge regression estimates a sub-frame residual on reference matches only.
    timing = np.clip(features @ params["coef"] + params["bias"], -1.5, 1.5)
    position = np.rint((t + timing) * 0.02 / STEP).astype(int).clip(0, n - 1)
    out = np.zeros((n, 76), np.float32)
    np.maximum.at(out, (position, p), conf)
    return out


def load(path=WEIGHTS):
    if not Path(path).is_file():
        raise ValueError(
            f"Missing {path}. See CONDUCTOR.md for the training instructions"
        )
    return load_weights(path)


def detect(maps, x, params):
    score = corrected(*proposals(maps, x), params, len(x))
    return np.where(score >= params["threshold"], score, 0.0)


def analyze(params, x, audio):
    from . import listener, pretrained
    from .transients import transients

    maps = pretrained.cached_maps(audio)
    # Match the cache precision used by the training pipeline.
    raw = listener.inputs(x, transients(audio))
    return detect(
        maps,
        raw.astype(np.float16).astype(np.float32),
        params,
    )
