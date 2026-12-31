"""Evidence for a new attack, including notes hidden inside a sustained pitch."""

from pathlib import Path

import numpy as np
from scipy.ndimage import maximum_filter1d, uniform_filter1d
from scipy.special import expit, logit

WEIGHTS = Path("data/evidence.npz")


def candidates(x, prediction, transients):
    """Propose at low threshold, then measure each candidate in its musical context."""
    pooled = (x[:, :, 0] + prediction[:, :, 0]) * 0.5
    support = maximum_filter1d(pooled, 7, axis=0, origin=-2)
    strength = np.maximum(prediction[:, :, 3], prediction[:, :, 4]) * support**0.6
    maxima = (strength == maximum_filter1d(strength, 7, axis=0)) & (strength >= 0.13)
    t, j = np.nonzero(maxima & (strength > np.pad(strength[:-1], ((1, 0), (0, 0)))))

    def at(a, delta=0):
        return a[(t + delta).clip(0, len(a) - 1), j]

    # A second attack is harder to identify while a pitch remains active.
    activity = uniform_filter1d(pooled, 5, axis=0)
    before, after = at(activity, -4), at(activity, 4)
    start = at(strength)
    family = x[:, :, 10:13]
    first = at(family, -3)
    last = at(family, 3)
    core = [
        start,
        logit(start.clip(0.001, 0.999)),
        at(prediction[:, :, 3]),
        at(prediction[:, :, 4]),
        at(support),
        before,
        after,
        after - before,
        at(activity, 9),
        at(activity, -9),
        at(pooled),
        at(prediction[:, :, 1]),
        at(prediction[:, :, 2]),
        j / 75,
        at(strength, -3),
        at(strength, 3),
        np.maximum(at(strength, -6), at(strength, 6)),
        at(x[:, :, 2]),
        at(maximum_filter1d(x[:, :, 2], 5, axis=0)),
        at(x[:, :, 1], 2),
        at(x[:, :, 8], 2),
        at(x[:, :, 8], 2) - at(x[:, :, 8], -2),
        at(x[:, :, 9], 2),
        np.max(last, axis=1),
        np.max(first, axis=1),
        abs(last - first).sum(axis=1),
    ]
    # Synchronous attacks and register competition. Remove the candidate itself
    # when counting other players so a lone loud note cannot corroborate itself.
    group = maximum_filter1d(strength, 3, axis=0)
    others = group.sum(axis=1)[t] - group[t, j]
    mass = group.sum(axis=1)
    rhythmic = []
    for shift in (-12, -7, -1, 1, 7, 12):
        nearby = j + shift
        rhythmic.append(group[t, nearby.clip(0, 75)] * ((nearby >= 0) & (nearby < 76)))
    local = uniform_filter1d(mass, 43)
    rhythmic.extend(
        [
            others,
            others / (local[t] + 0.1),
            (group[t] > 0.55).sum(axis=1) - (group[t, j] > 0.55).astype(int),
            group[t].max(axis=1),
            local[t],
            pooled[t].sum(1),
        ]
    )
    # Estimate a distribution over common inter-onset intervals from the whole
    # performance, then ask if this attack continues a local rhythmic pattern.
    pulse = np.maximum(mass - local, 0)
    delays = np.arange(6, 45)
    corr = np.array([pulse[d:] @ pulse[:-d] for d in delays])
    periods = delays[np.argsort(corr)[-3:]]
    for a in (group, pooled):
        scores = [at(a, int(d)) + at(a, -int(d)) for d in periods]
        rhythmic.append(np.max(scores, axis=0))
    # Short and long windows encode different evidence. A percussive accent
    # alone cannot tell us which pitch started.
    transient = []
    for delta in (-2, 0, 2):
        transient.extend(at(transients, delta).T)
    envelopes = x[:, :, 14:19]
    diff = at(envelopes, 2) - at(envelopes, -2)
    transient.extend([diff.mean(1), diff.max(1), diff.min(1), abs(diff).mean(1)])
    return t, j, np.column_stack(core + rhythmic + transient).astype(np.float32)


def posterior(features, params):
    """Laplace approximation to the posterior predictive for logistic regression."""
    x = (features - params["mean"]) / params["scale"]
    x = np.column_stack([np.ones(len(x)), np.clip(x, -5, 5)])
    variance = np.einsum("ij,ij->i", x @ params["cov"], x)
    return expit((x @ params["coef"]) / np.sqrt(1 + np.pi * variance / 8))


def tree_scores(features, params):
    """Evaluate the exported finite-feature regression trees with no pickle loader."""
    scores = np.full(len(features), float(params["intercept"]))
    ids = np.arange(len(features))
    for tree in params["trees"]:
        index = np.zeros(len(features), int)
        for _ in range(len(tree)):
            nodes = tree[index]
            split = nodes[:, 0].astype(int)
            if np.all(split < 0):
                break
            branch = np.where(
                features[ids, split] <= nodes[:, 1], nodes[:, 2], nodes[:, 3]
            )
            index = np.where(split < 0, index, branch).astype(int)
        else:
            raise ValueError("Invalid attack tree")
        scores += nodes[:, 4]
    return expit(scores)


def experts(features, params):
    """Soft routing based on previous pitch activity, without forcing a voice label."""
    predictions = []
    for kind in ("fresh", "held"):
        predictions.append(
            posterior(
                features,
                {k: params[k + "_" + kind] for k in ("mean", "scale", "coef", "cov")},
            )
        )
    weight = expit(10 * (features[:, 5] - 0.4))
    return (1 - weight) * predictions[0] + weight * predictions[1]


def select(
    t,
    j,
    features,
    window,
    trees,
    bayes,
    size,
    *,
    threshold=0.40,
    repeat_discount=0.10,
    pulse_weight=0.30,
):
    """Compare seven timings then suppress duplicate proposals for the same attack."""
    OFFSETS = np.arange(-3, 4)
    positions = t[:, None] + OFFSETS
    valid = (positions >= 0) & (positions < size)
    index = np.argmax(np.where(valid, window - 0.01 * abs(OFFSETS), -1), axis=1)
    frame = positions[np.arange(len(t)), index]
    local = window[np.arange(len(t)), index]
    scores = 0.5 * local + 0.25 * trees + 0.25 * bayes
    # A held pitch may show little growth when it is struck again.
    cutoff = threshold - repeat_discount * expit(10 * (features[:, 5] - 0.4))
    if pulse_weight:
        pattern = periodicity(frame, j, scores, size)
        # A metrical prior only lowers the evidence barrier for a possible repeat.
        cutoff -= pulse_weight * pattern * expit(10 * (features[:, 5] - 0.4))
    ids = np.flatnonzero(scores >= cutoff)
    taken = np.zeros((size, 76), bool)
    refined = np.zeros((size, 76), np.float32)
    for i in ids[np.argsort(-scores[ids], kind="stable")]:
        a, p = frame[i], j[i]
        if not taken[a, p]:
            refined[a, p] = scores[i]
            taken[max(0, a - 3) : a + 4, p] = True
    return refined


def load(path=WEIGHTS):
    with np.load(path, allow_pickle=False) as data:
        return dict(data)


def detect(x, prediction, audio, params, net, *, rhythm=True, second=None):
    from .attack_window import score
    from .transients import transients

    flux = transients(audio)
    t, j, f = candidates(x, prediction, flux)
    local = score([net], x, flux, t, j)
    selected = select(
        t,
        j,
        f,
        local,
        tree_scores(f, params),
        experts(f, params),
        len(x),
        pulse_weight=0.30 if rhythm else 0,
    )

    if second is not None:
        from . import listener

        direct = listener.strength(listener.predict(second, listener.inputs(x, flux)))
        selected *= maximum_filter1d(direct, 5, axis=0) >= 0.35
    return selected


def periodicity(frame, pitch, scores, size):
    """Agreement with two other attacks equally spaced on the same pitch.

    Look for a pulse in either direction or across a missing centre. The
    candidate being assessed contributes no evidence to its own neighbours.
    """
    mass = np.zeros((size, 76), np.float32)
    np.maximum.at(mass, (frame, pitch), scores)
    smooth = maximum_filter1d(mass, 3, axis=0, mode="constant")
    padded = np.pad(smooth, ((67, 67), (0, 0)))
    support = np.zeros(len(frame))
    for d in range(6, 34):
        a, b = padded[frame + 67 - d, pitch], padded[frame + 67 + d, pitch]
        support = np.maximum(
            support,
            np.maximum.reduce(
                [
                    a * b,
                    a * padded[frame + 67 - 2 * d, pitch],
                    b * padded[frame + 67 + 2 * d, pitch],
                ]
            ),
        )
    return support
