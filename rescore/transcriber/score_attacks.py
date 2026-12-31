"""Non-causal evidence for orchestral attacks on a shared performance clock."""

import numpy as np
from scipy.ndimage import maximum_filter1d

from . import onset_fusion
from .evidence import tree_scores
from .orchestral import PART_PITCHES, STEP, _spectrum
from .salience import harmonic_salience
from .transients import transients


def acoustics(audio, notes, attacks):
    """Reconstruct the direct acoustic columns in the v7 + v8 research cache.

    Deliberately exclude predictions by models previously fitted on Beethoven.
    The original v7 spectral slice starts with contrast at the *second* partial.
    """
    n = len(notes[::2])
    salience = harmonic_salience(audio, len(notes))[::2, PART_PITCHES]
    peaks, ratio = _spectrum(audio, n, PART_PITCHES)
    out = np.empty((n, len(PART_PITCHES), 28), np.float16)
    out[:, :, 0] = notes[::2, PART_PITCHES]
    out[:, :, 1] = attacks[::2, PART_PITCHES]
    out[:, :, 2] = np.linspace(-1, 1, len(PART_PITCHES), dtype=np.float32)
    out[:, :, 3] = salience
    out[:, :, 4:9] = peaks[:, :, :5]
    out[:, :, 9:13] = ratio[:, :, 1:5]
    out[:, :, 13] = ratio[:, :, 5:].mean(axis=2)
    del peaks, ratio
    out[:, :, 14:] = transients(audio)
    return out


def _neighbours(t, p, scores, size, floor):
    """Distance to earlier and later confident attacks of the same pitch."""
    key = p * (size + 1000) + t
    strong = np.sort(key[scores >= floor])
    pos = np.searchsorted(strong, key)
    left = np.r_[-1000, strong][pos]
    right = np.r_[strong, strong.max(initial=0) + size + 1000][
        np.searchsorted(strong, key, side="right")
    ]
    return np.minimum(120, key - left), np.minimum(120, right - key)


def ensemble(maps, x, t, p, base):
    """Leave the candidate out of chord and rhythm votes in both directions."""
    on = np.maximum(maps[:, :, 0], maps[:, :, 3]).astype(np.float32)
    strength = base[:, 0]
    peak = np.zeros_like(on)
    peak[t, p] = strength
    mass = peak.sum(1)
    frame = np.maximum(maps[:, :, 1], maps[:, :, 4]).astype(np.float32)
    off = np.maximum(maps[:, :, 2], maps[:, :, 5]).astype(np.float32)
    cols = []
    for floor in (.02, .1, .32):
        before, after = _neighbours(t, p, strength, len(on), floor)
        cols.extend((before, after, np.abs(before - after)))
    # Weak local maxima next to a much stronger peak readily cause duplicates.
    for span in (5, 9, 17):
        top = maximum_filter1d(on, span, axis=0)[t, p]
        cols.extend((top, strength / np.maximum(top, 1e-5)))
    for lag in [-2, -1, 1, 2]:
        a = (t + lag).clip(0, len(on) - 1)
        cols.extend((on[a, p] / np.maximum(strength, 1e-5), off[a, p], frame[a, p]))
    padded = np.pad(peak, ((70, 70), (0, 0)))
    other = np.pad(mass, 70)
    for radius in (1, 2, 4, 7):
        lags = np.arange(-radius, radius + 1)
        at = t[:, None] + 70 + lags
        support = other[at] - padded[at, p[:, None]]
        total = support.sum(1)
        center = (support @ lags) / (total + .05)
        spread = (support @ (lags ** 2)) / (total + .05) - center ** 2
        cols.extend((total, center, spread, support.max(1)))
    # Discount small local fluctuations in the pitch contour. A rest preceding
    # the note and a following sustain are evidence independent of peak height.
    for sign in (-1, 1):
        indices = (t[:, None] + sign * np.arange(1, 14)).clip(0, len(on)-1)
        hold = frame[indices, p[:, None]]
        end = off[indices, p[:, None]]
        cols.extend((hold.min(1), hold.mean(1), end.max(1), hold[:, :4].min(1)))
        high = (hold >= .3).cumprod(1)
        cols.append(high.sum(1))
    # Rhythmic support from other players. This also works when the pitch of
    # a repeated figure changes. Use peaks that straddle or precede/follow t.
    pulse = maximum_filter1d(np.minimum(other, 3), 3)
    surround = np.zeros(len(t))
    one_side = np.zeros(len(t))
    recurring = np.zeros(len(t))
    same = maximum_filter1d(padded, 3, axis=0)
    c = 70 + t
    for d in range(5, 35):
        a, b = pulse[c - d], pulse[c + d]
        surround = np.maximum(surround, a * b)
        one_side = np.maximum.reduce((one_side, a * pulse[c - 2*d], b * pulse[c + 2*d]))
        recurring = np.maximum.reduce((recurring, same[c-d, p] * b, same[c+d, p] * a))
    cols.extend((surround, one_side, recurring))
    # The acoustic attack may precede the neural model's pitch decision.
    body = np.rint(t * .02 / STEP).astype(int)
    i = (body[:, None] + np.arange(-5, 6)).clip(0, len(x) - 1)
    for channel in (0, 1, 3, 4, 14, 18, 20, 25):
        signal = x[i, p[:, None], channel].astype(np.float32)
        a, b = signal[:, :4].mean(1), signal[:, -4:].mean(1)
        cols.extend((b-a, signal.max(1), signal.argmax(1)))
    return np.column_stack(cols).astype(np.float32)


def candidates(maps, x, view):
    window, minimum = (7, .023) if view == "control" else (3, .006)
    t, p, f = onset_fusion.proposals(maps, x, window=window, minimum=minimum)
    if view == "ensemble":
        f = np.column_stack((f, ensemble(maps, x, t, p, f)))
    return t, p, f


def scores(t, f, params):
    """Return probabilities and continuous seconds, before any time snapping."""
    posterior = tree_scores(f, params)
    shift = np.clip(f @ params["coef"] + params["bias"], -1.5, 1.5)
    return posterior, np.maximum(0, (t + shift) * .02)


def select(t, p, posterior, at, threshold, gap=.07):
    """Retain the more credible of two near-coincident same-pitch peaks."""
    ids = np.flatnonzero(posterior >= threshold)
    if not len(ids) or gap <= 0:
        return ids
    kept = np.zeros(len(t), bool)
    # Select only within local neighbourhoods; a trill can contain many notes.
    order = ids[np.lexsort((at[ids], p[ids]))]
    seconds = at[order]
    edges = np.flatnonzero((np.diff(p[order]) != 0) | (np.diff(seconds) >= gap)) + 1
    for group in np.split(order, edges):
        if len(group) == 1:
            kept[group] = True
            continue
        remaining = group[np.argsort(-posterior[group], kind="stable")]
        while len(remaining):
            best = remaining[0]
            kept[best] = True
            remaining = remaining[np.abs(at[remaining] - at[best]) >= gap]
    return np.flatnonzero(kept)


def posterior(maps, x, params, view="control"):
    """Return candidate indices, proposal probabilities and corrected times."""
    t, p, f = candidates(maps, x, view)
    probability, at = scores(t, f, params)
    return t, p, probability, at


def endpoints(maps, t, p, at):
    """Find release evidence, constrained by the *selected* next reattack.

    Keep several release hypotheses so the written-value model can distinguish
    a short articulation from a genuine rest. All times in seconds.
    """
    ends = np.empty((len(t), 3), float)
    slot = (maps[t, p, 3] > maps[t, p, 0]).astype(int)
    for key in np.unique(p):
        ids = np.flatnonzero(p == key)
        ids = ids[np.argsort(t[ids])]
        stop = np.r_[at[ids[1:]], len(maps) * .02]
        for voice in range(2):
            which = slot[ids] == voice
            take = ids[which]
            if not len(take):
                continue
            hold = maps[:, key, 1 + 3 * voice].astype(float)
            off = maps[:, key, 2 + 3 * voice].astype(float)
            release = (off >= .25) & (off == maximum_filter1d(off, 3))
            quiet = (hold[:-1] < .38) & (hold[1:] < .38)
            silent = (hold[:-2] < .15) & (hold[1:-1] < .15) & (hold[2:] < .15)
            for j, trigger in enumerate((release, quiet, silent)):
                times = np.r_[np.flatnonzero(trigger), len(hold)]
                value = times[np.searchsorted(times, np.minimum(len(hold), t[take] + 2))]
                ends[take, j] = np.minimum(value * .02, stop[which])
    return np.maximum(ends, at[:, None] + .04)


def to_notes(maps, t, p, probability, at, *, threshold=.28, gap=.07):
    ids = select(t, p, probability, at, threshold, gap)
    ends = endpoints(maps, t[ids], p[ids], at[ids])
    result = []
    for i, (release, quiet, silent) in zip(ids, ends, strict=True):
        result.append({
            "start": float(at[i]), "end": float(min(release, quiet)), "pitch": int(p[i]) + 24,
            "odds": float(probability[i]), "frame": int(t[i]), "quiet": float(quiet),
            "release": float(release), "silent": float(silent),
            "instrument": None, "program": None,
        })
    return sorted(result, key=lambda r: (r["start"], r["pitch"]))
