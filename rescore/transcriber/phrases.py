"""Follow bass and inner lines together, using recurring figures as soft evidence."""

import numpy as np
from scipy.fft import rfft
from scipy.ndimage import maximum_filter1d, uniform_filter1d

from .rhythm import duration_costs
from .structure import _grid
from ..score.sheet import DIV


def related_bars(notes, width):
    """Align bar centres by chroma over neighbouring bars, allowing key changes."""
    count = len(notes) // width
    chroma = np.stack(
        [np.maximum(notes[:, p::12] - 0.2, 0).max(1) for p in range(12)], axis=-1
    )
    beats = chroma.reshape(count, width // DIV, DIV, 12).mean(2)
    context = np.concatenate(
        [np.pad(beats, ((1, 1), (0, 0), (0, 0)))[i : i + count] for i in range(3)],
        axis=1,
    )
    context[:, width // DIV : 2 * (width // DIV)] *= 1.6
    context /= np.maximum(np.linalg.norm(context, axis=(1, 2))[:, None, None], 1e-6)
    flat = context.reshape(count, -1)
    ids = np.arange(count)
    best = np.zeros(count)
    match = ids.copy()
    shift = np.zeros(count, int)
    for semitones in (0, -1, 1, -2, 2, -3, 3, -4, 4, -5, 5, 6):
        other = np.roll(context, semitones, axis=2).reshape(count, -1)
        for i in range(0, count, 128):
            s = slice(i, i + 128)
            similarity = flat[s] @ other.T
            similarity[abs(ids[s, None] - ids[None, :]) < 3] = 0
            if semitones:
                similarity -= 0.035
            q = similarity.argmax(1)
            peak = similarity[np.arange(len(q)), q]
            win = peak > best[s]
            best[s] = np.maximum(peak, best[s])
            match[s] = np.where(win, q, match[s])
            shift[s] = np.where(win, semitones, shift[s])
    return match, shift, np.clip((best - 0.78) / 0.18, 0, 1)


def borrow(support, attacks, width, alignment):
    """A clearer occurrence can support a locally audible note, never add it alone."""
    match, shift, confidence = alignment
    source = np.repeat(match, width) * width + np.arange(len(support)) % width
    cols = np.arange(support.shape[1]) - np.repeat(shift, width)[:, None]
    valid = (cols >= 1) & (cols < support.shape[1])
    index = (source[:, None], cols.clip(0, support.shape[1] - 1))
    gate = (
        np.repeat(confidence, width)[:, None]
        * valid
        * np.clip((support - 0.15) / 0.20, 0, 1)
    )
    guide = support[index]
    pulse = maximum_filter1d(attacks, 3, axis=0)[index]
    return support + 0.3 * gate * np.maximum(
        guide - support, 0
    ), attacks + 0.35 * gate * np.maximum(pulse - attacks, 0)


def spatial(path, times):
    """Pan of each pitch's first four partials on the original stereo clock."""
    import soundfile as sf

    with sf.SoundFile(path) as f:
        if f.channels != 2:
            return None
        size = 8192
        centers = np.rint((times[:-1] + times[1:]) * 0.5 * f.samplerate).astype(int)
        bins = (
            440
            * 2 ** ((np.arange(109) - 69) / 12)[:, None]
            * np.arange(1, 5)
            * size
            / f.samplerate
        )
        taper = np.hanning(size).astype(np.float32)
        pan = np.zeros((len(centers), 109), np.float32)
        for a in range(0, len(centers), 64):
            ids = centers[a : a + 64]
            start = max(0, ids.min() - size // 2)
            end = min(len(f), ids.max() + size // 2)
            if end <= start:
                continue
            f.seek(int(start))
            x = f.read(int(end - start), dtype="float32")
            x = np.pad(x, ((size // 2, size // 2), (0, 0)))
            frames = np.lib.stride_tricks.sliding_window_view(x, size, axis=0)
            spec = abs(rfft(frames[(ids - start).clip(0, len(frames) - 1)] * taper))
            mag = maximum_filter1d(spec, 5, axis=-1)
            level = (
                mag[:, :, np.rint(bins).astype(int).clip(max=size // 2)]
                * (bins < size // 2)
            ).sum(-1)
            left, right = level[:, 0], level[:, 1]
            pan[a : a + len(ids)] = (right - left) / (left + right + 1e-6)
    return uniform_filter1d(pan, 3, axis=0)


def _motions(previous, current, attacks, timbre, pan, t, low):
    p = previous[:, None]
    q = current[None, :]
    step = abs(q - p)
    change = step > 0
    cost = 0.19 + (0.024 if low else 0.036) * np.minimum(step, 18) + 0.25 * (step == 12)
    if timbre is not None:
        sim = timbre[t - 1, previous] @ timbre[t, current].T
        cost += 0.32 * (1 - sim)
    if pan is not None:
        cost += 0.35 * abs(pan[t - 1, p] - pan[t, q])
    cost = np.where((p == 0) | (q == 0), 0.32, cost)
    cost += np.where(q > 0, (0, 0.20, 0.05, 0.20)[t % DIV] - 0.38 * attacks[t, q], 0)
    return cost * change


def _segments(path, attacks, seed, width):
    costs = duration_costs(seed, width)
    events = []
    for i, p in enumerate(path):
        if not p:
            continue
        if i and p == path[i - 1]:
            a, d, _ = events[-1]
            penalty = costs[a % width, min(d, costs.shape[1]) - 1]
            # A pulse alone cannot split a held note.
            if attacks[i, p] < 0.64 + min(0.14, penalty * 0.32):
                events[-1][1] += 1
                continue
        events.append([i, 1, int(p)])
    return events


def joint(
    bass, inner, attacks, lead, tones, width, timbre, seeds, *, pan=None, alignment=None
):
    """Viterbi on simultaneous pitch pairs, including silence in either line."""
    n, size = bass.shape
    tune = _grid(lead, n)[0]
    keys = np.arange(size)
    low, mid = bass.copy(), inner.copy()
    if alignment is not None:
        low, a = borrow(low, attacks, width, alignment)
        mid, b = borrow(mid, attacks, width, alignment)
        attacks = np.maximum(a, b)
    low[:, 61:] = 0
    mid[:, :48] = 0
    mid[:, 84:] = 0
    for x in (low, mid):
        x[np.arange(n), tune] = 0
    lower = np.maximum(low - 0.28, 0)
    low /= 1 + 2.5 * (lower.cumsum(1) - lower)
    low[:, 54:61] *= 0.8
    mid[((keys - tune[:, None]) % 12 == 0) & (tune[:, None] > 0)] *= 0.55

    def candidates(x):
        scores = x - 0.31 + 0.055 * tones[:, keys % 12]
        scores[x < 0.16] = -100
        scores[:, 0] = 0
        # Silence remains available even at maximum orchestral density.
        notes = np.argpartition(-scores[:, 1:], 4, axis=1)[:, :4] + 1
        return np.column_stack([np.zeros(n, int), notes]), scores

    lows, lscore = candidates(low)
    mids, mscore = candidates(mid)
    pairs = np.stack([np.repeat(lows, 5, axis=1), np.tile(mids, (1, 5))], axis=2)
    p, q = pairs[:, :, 0], pairs[:, :, 1]
    idx = np.arange(n)[:, None]
    emission = lscore[idx, p] + mscore[idx, q]
    both = (p > 0) & (q > 0)
    emission[both & (p >= q)] = -100
    emission[both & ((q - p) % 12 == 0)] -= 0.22
    back = np.zeros((n, 25), np.int16)
    score = emission[0]
    for t in range(1, n):
        paths = score[:, None] - _motions(p[t - 1], p[t], attacks, timbre, pan, t, True)
        paths -= _motions(q[t - 1], q[t], attacks, timbre, pan, t, False)
        back[t] = paths.argmax(0)
        score = paths.max(0) + emission[t]
        score -= score.max()
    selected = np.zeros(n, int)
    selected[-1] = score.argmax()
    for t in range(n - 1, 0, -1):
        selected[t - 1] = back[t, selected[t]]
    return tuple(
        _segments(line[np.arange(n), selected], attacks, seed, width)
        for line, seed in zip((p, q), seeds, strict=True)
    )


def consensus(original, paired, attacks, width):
    """Preserve the long-span path. Use joint evidence to resolve reattacks.

    A beta-binomial model estimates the probability of an onset at each bar
    position from neighbouring bars. Each bar supplies one trial per position,
    irrespective of the number of detectors that proposed it.
    """
    n = len(attacks)
    if not original:
        return []
    old_pitch, old_start = _grid(original, n)
    new_pitch, new_start = _grid(paired, n)
    common = old_start & new_start & (old_pitch == new_pitch)
    grid = (old_start | new_start).reshape(-1, width)
    starts = grid.astype(int).cumsum(axis=0)
    starts = np.vstack([np.zeros(width, int), starts])
    result = []
    for at, d, p in original:
        # Candidates can only split this pitch when it actually continues.
        for tick in [
            at,
            *[t for t in range(at + 1, at + d) if new_start[t] and new_pitch[t] == p],
        ]:
            if (
                not result
                or result[-1][2] != p
                or (tick == at and sum(result[-1][:2]) != tick)
            ):
                result.append([tick, at + d - tick, p])
                continue
            bar, phase = divmod(tick, width)
            lo, hi = max(0, bar - 4), min(len(grid), bar + 5)
            hits = starts[hi, phase] - starts[lo, phase] - int(grid[bar, phase])
            # Beta(1,3) is a weak prior for an onset on one tick out of four.
            probability = (hits + 1) / (hi - lo - 1 + 4)
            strength = float(attacks[tick, p])
            odds = probability / (1 - probability)
            odds *= (5.0 if common[tick] else 0.75) * np.exp(5 * (strength - 0.75))
            if tick > at:
                # Each added start must have local support and two ticks of room.
                if (
                    odds < 1
                    or strength < 0.64
                    or tick - result[-1][0] < 2
                    or at + d - tick < 2
                ):
                    continue
                result[-1][1] = tick - result[-1][0]
                result.append([tick, at + d - tick, p])
            elif odds < 1:
                result[-1][1] += d
            else:
                result.append([tick, d, p])
    return result
