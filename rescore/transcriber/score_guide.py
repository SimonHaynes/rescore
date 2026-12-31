"""Optional alignment of an unaligned, matching concert-pitch MIDI score."""

import numpy as np
from scipy.ndimage import maximum_filter1d

from .orchestral import STEP


def midi_notes(path):
    """Return ``(start_seconds, end_seconds, midi_pitch)`` from an unaligned MIDI."""
    try:
        import mido
    except ImportError as exc:
        raise ValueError("Install the research extra for MIDI assistance") from exc
    from collections import defaultdict, deque

    active, result = defaultdict(deque), []
    clock = 0.0
    for message in mido.MidiFile(path):  # merged tracks, times are seconds
        clock += message.time
        if message.type not in ("note_on", "note_off") or message.channel == 9:
            continue
        if message.type == "note_on" and message.velocity:
            active[(message.channel, message.note)].append(clock)
        elif active[(message.channel, message.note)]:
            start = active[(message.channel, message.note)].popleft()
            if clock > start:
                result.append((start, clock, message.note))
    return sorted(result)


def align(score, activity, attack, step=STEP):
    """Viterbi search over possible start times of successive score chords."""
    events = {}
    for a, b, p in score:
        if 24 <= p <= 99:
            events.setdefault(round(a, 4), set()).add(p)
    if not events:
        return [], 0.0
    times = np.array(sorted(events))
    lengths = np.diff(times, prepend=times[0])
    n = len(activity)
    if len(times) > n or n < 2 or n * len(times) > 40_000_000:
        return [], 0.0
    expected = (n - 1) / max(max(b for a, b, p in score), 0.01)
    onset = maximum_filter1d(attack, 3, axis=0) * 0.35 + 0.65 * attack
    support = maximum_filter1d(activity, 7, axis=0, origin=-2)
    idx = np.arange(n)
    back = np.zeros((len(times), n), np.int32)
    scores = np.zeros(n)
    for i, clock in enumerate(times):
        pitches = np.array(sorted(events[clock])) - 24
        evidence = (onset[:, pitches] * np.sqrt(support[:, pitches])).mean(1)
        if i:
            nominal = max(1, lengths[i] * expected)
            delta = np.unique(
                np.linspace(
                    1,
                    min(n - 1, max(6, int(nominal * 2.3) + 2)),
                    min(96, max(6, int(nominal * 2.3) + 2)),
                )
                .round()
                .astype(int)
            )
            prev = idx[:, None] - delta
            cost = 0.23 * ((delta - nominal) / (2 + 0.40 * nominal)) ** 2
            paths = scores[prev.clip(min=0)] - cost
            paths[prev < 0] = -np.inf
            back[i] = idx - delta[paths.argmax(1)]
            scores = paths.max(1)
        else:
            scores = -0.00012 * (idx - clock * expected) ** 2
        scores += np.sqrt(len(pitches)) * (
            1.5 * evidence + 0.2 * support[:, pitches].mean(1)
        )
    point = int(np.argmax(scores - 0.00012 * (idx - times[-1] * expected) ** 2))
    result = []
    checks = []
    for i in range(len(times) - 1, -1, -1):
        for p in events[times[i]]:
            result.append((point * step, p))
            checks.append(float(support[point, p - 24]))
        point = back[i, point]
    return sorted(result), float(np.mean(checks))


def confidence_check(estimates, confidence, detected):
    """Require coverage in both directions to reject sparse mismatched guides."""
    mask = np.zeros_like(detected, dtype=bool)
    if not estimates:
        return False, 0.0
    t, p = np.asarray(estimates).T
    mask[np.rint(t / STEP).astype(int), p.astype(int) - 24] = True
    audio = detected > 0
    recall = (maximum_filter1d(audio, 7, axis=0) & mask).sum() / max(1, mask.sum())
    precision = (maximum_filter1d(mask, 7, axis=0) & audio).sum() / max(1, audio.sum())
    agreement = float(2 * recall * precision / max(1e-8, recall + precision))
    return bool(confidence >= 0.5 and agreement >= 0.3), agreement


def guide_attacks(score, model, selected):
    """Replace nearby starts only in locally supported passages of a verified match."""
    activity = model[:, :, 0]
    estimates, confidence = align(
        score, activity, np.maximum(model[:, :, 3], model[:, :, 4])
    )
    return apply_alignment(estimates, confidence, activity, selected)


def apply_alignment(estimates, confidence, activity, selected):
    """Validate a computed alignment and insert locally supported guide starts."""
    accepted, agreement = confidence_check(estimates, confidence, selected)
    report = {
        "accepted": accepted,
        "pitch_support": round(confidence, 3),
        "agreement": round(agreement, 3),
        "used": 0,
    }
    if not accepted:
        return selected, report
    local = maximum_filter1d(activity, 7, axis=0, origin=-2)
    times, pitches = np.asarray(estimates).T
    ids = np.rint(times / STEP).astype(int)
    cols = pitches.astype(int) - 24
    support = local[ids, cols]
    out = selected.astype(np.float32, copy=True)
    # Remove duplicate proposals before inserting any guide entries, so
    # two distinct written reattacks do not suppress each other.
    keep = []
    for t, j, s in zip(ids, cols, support, strict=True):
        a, b = np.searchsorted(ids, [t - 43, t + 44])
        if s < 0.22 or support[a:b].mean() < 0.5:
            continue
        out[max(t - 3, 0) : t + 4, j] = 0
        keep.append((t, j))
    for t, j in keep:
        out[t, j] = max(0.55, local[t, j])
    report["used"] = len(keep)
    return out, report
