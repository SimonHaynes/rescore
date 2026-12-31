"""Connect beat-level harmony, recurring phrases and three instrumental lines."""

import numpy as np
from scipy.fft import rfft
from scipy.ndimage import maximum_filter1d

from .audio import RATE
from .harmony import progression
from .rhythm import decode_line
from .salience import foreground
from .lead_sheet import DIV, _chroma, _melody


def partials(audio, times, size):
    """Local timbre cue for each pitch, using the shapes of its first six partials."""
    if audio is None:
        return None
    window = 4096
    positions = np.rint(RATE * (times[1:] + times[:-1]) / 2).astype(int)
    padded = np.pad(audio, window // 2)
    frames = np.lib.stride_tricks.sliding_window_view(padded, window)
    freq = 440 * 2 ** ((np.arange(size) - 69) / 12)
    bins = np.rint(freq[:, None] * np.arange(1, 7) * window / RATE).astype(int)
    # Ignore partials above Nyquist instead of folding them back.
    envelope = np.zeros((len(positions), size, 6), dtype=np.float32)
    taper = np.hanning(window).astype(np.float32)
    for start in range(0, len(positions), 128):
        centres = positions[start : start + 128]
        block = frames[centres.clip(0, len(audio))] * taper
        spectrum = maximum_filter1d(abs(rfft(block)), 3, axis=1)
        values = np.sqrt(spectrum[:, bins.clip(max=window // 2)])
        values[:, bins > window // 2] = 0
        envelope[start : start + 128] = values
    return envelope / np.maximum(np.linalg.norm(envelope, axis=2, keepdims=True), 1e-5)


def repeats(strength, meter):
    """Find a distant match for each beat in the context of its surrounding bars."""
    frames = _chroma(np.maximum(strength - 0.2, 0)).reshape(-1, DIV, 12).mean(axis=1)
    frames /= np.maximum(np.linalg.norm(frames, axis=1, keepdims=True), 0.08)
    width = 2 * meter + 1
    context = np.lib.stride_tricks.sliding_window_view(
        np.pad(frames, ((meter, meter), (0, 0))), width, axis=0
    ).reshape(len(frames), -1)
    context /= np.maximum(np.linalg.norm(context, axis=1, keepdims=True), 1e-5)
    index = np.arange(len(frames))
    nearest = index.copy()
    confidence = np.zeros(len(index))
    for start in range(0, len(index), 128):
        ids = index[start : start + 128]
        score = context[ids] @ context.T
        score[abs(ids[:, None] - index) <= 2 * meter] = 0
        match = score.argmax(axis=1)
        best = score.max(axis=1)
        nearest[ids] = np.where(best > 0.80, match, ids)
        confidence[ids] = np.clip((best - 0.80) / 0.16, 0, 1)
    return nearest, confidence


def _grid(notes, length):
    pitch = np.zeros(length, dtype=int)
    attacks = np.zeros(length, dtype=bool)
    for t, d, p in notes:
        pitch[t : t + d] = p
        attacks[t] = True
    return pitch, attacks


def _support(
    strength, attacks, width, timbre, occupied, tones=None, *, bass=False, learned=None
):
    """Trace the lower and inner lines. A pitch already assigned cannot be reused."""
    clean = strength.copy()
    doubling = np.zeros_like(clean, dtype=bool)
    for line in occupied:
        pitch, _ = _grid(line, len(clean))
        clean[np.arange(len(clean)), pitch] = 0
        if not bass:
            doubling |= (pitch[:, None] > 0) & (
                (np.arange(clean.shape[1]) - pitch[:, None]) % 12 == 0
            )
    if bass:
        clean[:, 61:] = 0
        # Downweight higher chord members only when another low voice is audible.
        lower = np.cumsum(np.maximum(clean - 0.28, 0), axis=1) - np.maximum(
            clean - 0.28, 0
        )
        clean /= 1 + 2.5 * lower
        clean[:, 54:61] *= 0.8
        # A doubled bass often alternates in strength between two octaves.
        # Share evidence so that a continuous register can win over switching.
        doubled = np.maximum(clean[:, :-12], clean[:, 12:])
        clean[:, :-12] += 0.58 * (doubled - clean[:, :-12]) * (clean[:, :-12] > 0.18)
        clean[:, 12:] += 0.58 * (doubled - clean[:, 12:]) * (clean[:, 12:] > 0.18)
    else:
        # A held inner part can keep sounding when the melody or bass comes
        # to its octave. Discount overtones without cutting that part off.
        clean[doubling] *= 0.53
        clean[:, :48] = 0
        clean[:, 84:] = 0
    seeds = _melody(clean, attacks, rest=0.3)
    values = clean - 0.28
    if tones is not None:
        values += 0.052 * tones[:, np.arange(clean.shape[1]) % 12]
    values[clean == 0] = -10
    values[:, 0] = 0
    onset = np.maximum(attacks - 0.4, 0) * 0.55
    if learned is not None:
        # A repeated pitch may never dip below the activity threshold. A second
        # attack can start a new note without inserting a rest into the part.
        onset = np.maximum(onset, learned * (clean > 0.23))
    else:
        for t, _, p in seeds:
            if t and attacks[t, p] > 0.62 and attacks[t, p] > attacks[t - 1, p] + 0.13:
                onset[t, p] = 0.8
    return decode_line(values, onset, seeds, width, timbre, bass=bass)


def refine(sheet, tune, strength, attacks, harmonics, audio, times, *, prior=None):
    meter = sheet["meter"]
    width = meter * DIV
    length, size = strength.shape
    timbre = partials(audio, times, size)
    nearest, confidence = repeats(strength, meter)
    lows = _support(strength, attacks, width, timbre, [], bass=True)
    tones = progression(sheet, strength, lows, nearest, confidence)
    values, _ = foreground(harmonics, strength, attacks)
    if prior is not None:
        # The path already accounts for register and motion. Retain fractional
        # occupancy at changes so meter and harmony can settle close calls.
        values = 0.22 * values + 1.75 * prior
    ticks = np.arange(length)
    pcs = np.arange(size) % 12
    pitch, starts = _grid(tune, length)
    # Weak chord preferences on the beat leave passing tones and suspensions free.
    values[:, 1:] += (0.015 + 0.04 * (ticks % DIV == 0))[:, None] * tones[:, pcs[1:]]
    onset = np.maximum(attacks - 0.4, 0) * 0.58
    onset[ticks[starts], pitch[starts]] += 0.4
    decisions = sheet.get("detection", {}).get("decisions", [])
    if decisions:
        model = np.repeat([d["source"] == "sheetsage2" for d in decisions], width)
        if prior is not None:
            # Give a supported second reading room to recover rests and repeated
            # attacks. The orchestral vote has a larger scale than foreground().
            values[model] *= 0.45
        active = model & (pitch != 0)
        # Treat the recognizer as a vote for the pitch class. Doublings should
        # be resolved from the actual register and motion of the instrument.
        matching = active[:, None] & (pitch[:, None] % 12 == pcs[1:])
        values[active, 1:] *= 0.5
        values[:, 1:] += 0.57 * matching
        values[ticks[active], pitch[active]] += 0.09
        onset[:, 1:] = np.where(matching & starts[:, None], 0.87, onset[:, 1:])
        onset[ticks[starts & active], pitch[starts & active]] = 1
        # Respect space between phrases. A lone bass or a sustained backing
        # chord is particularly likely to be mistaken for a new melodic entry.
        values[model & ~active, 0] += 0.44
        values[model & (pitch == 0), 1:48] -= 0.4
        noisy = np.repeat(["broadband noise" in d["flags"] for d in decisions], width)
        values[noisy & (strength[:, 48:].max(axis=1) < 0.17), 0] += 1.2
    match = nearest[ticks // DIV] * DIV + ticks % DIV
    weight = confidence[ticks // DIV]
    related = pitch[match]
    quiet = np.repeat([bar["energy"] < 0.035 for bar in sheet["bars"]], width)
    values[quiet, 0] += 0.55
    similar = (related[:, None] != 0) & (related[:, None] % 12 == pcs[1:])
    supported = (harmonics[:, 1:] > 0.33) | (strength[:, 1:] > 0.26)
    values[:, 1:] += 0.16 * weight[:, None] * (similar & supported)
    onset[:, 1:] += 0.32 * (weight * starts[match])[:, None] * (similar & supported)
    melody = decode_line(values, onset, tune, width, timbre)
    if not melody:
        raise ValueError("No supported melody detected")
    bass = _support(strength, attacks, width, timbre, [melody], tones, bass=True)
    inner = _support(strength, attacks, width, timbre, [melody, bass], tones)
    for i, bar in enumerate(sheet["bars"]):
        if decisions:
            decisions[i]["before_structure"] = bar["melody"]
        bar["melody"], bar["bass"], bar["response"] = [], [], []
        first = i * meter
        where = first + int(confidence[first : first + meter].argmax())
        if confidence[where] > 0.3:
            bar["repeat"] = {
                "bar": int(nearest[where] // meter) + 1,
                "beat": int(nearest[where] % meter) + 1,
                "local_beat": where - first + 1,
                "weight": round(float(confidence[where]), 2),
            }
    for label, line in (("melody", melody), ("bass", bass), ("response", inner)):
        for t, d, p in line:
            sheet["bars"][t // width][label].append([t % width, d, p])
