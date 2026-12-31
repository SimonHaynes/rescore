"""Reduce a polyphonic recording to a reusable concert-pitch lead sheet."""

import itertools
from pathlib import Path

import numpy as np

from .audio import RATE, decode, predict
from .pulse import FPS, grid
from .salience import foreground, harmonic_salience
from ..score.sheet import CHORDS, DIV


def _path(emission, penalty):
    """Most likely sequence under a cost for switching between states."""
    score = emission[0]
    links = []
    for row in emission[1:]:
        choices = score[:, None] - penalty
        links.append(choices.argmax(axis=0))
        score = choices.max(axis=0) + row
    path = [score.argmax()]
    for link in reversed(links):
        path.append(link[path[-1]])
    return path[::-1]


def _melody(strength, attacks, rest=0.213):
    mids = np.arange(strength.shape[1])
    # Prefer the upper voice, allowing a solo bass or an exposed inner line through.
    weight = np.interp(
        mids,
        [0, 34, 47, 57, 65, 76, 87, 96, 108],
        [0.5, 0.54, 0.62, 0.82, 1, 1.2, 1.25, 0.8, 0.45],
    )
    salience = strength * weight + 0.12 * np.maximum(attacks - 0.35, 0)
    salience[:, 0] = rest
    distance = abs(mids[:, None] - mids)
    penalty = 0.19 * (distance > 0) + 0.027 * np.minimum(distance, 18)
    penalty[0, :] = penalty[:, 0] = 0.29
    penalty[0, 0] = 0
    path = _path(salience, penalty)
    return _events(path, strength, attacks)


def _events(path, strength, attacks):
    events = []
    for t, p in enumerate(path):
        if not p:
            continue
        # Retain clear re-attacks, suppress tremolo and small onset ripples.
        if events and events[-1][2] == p and sum(events[-1][:2]) == t:
            attack = attacks[t, p]
            if (
                events[-1][1] < 2
                or attack < 0.62
                or attack < attacks[t - 1, p] + 0.13
                or strength[t - 1, p] > strength[t, p] + 0.04
            ):
                events[-1][1] += 1
                continue
        events.append([t, 1, int(p)])
    return events


def _chroma(x):
    return np.stack([x[:, i::12].sum(axis=1) for i in range(12)], axis=1)


def _profiles():
    profiles = {
        "major": [
            6.35,
            2.23,
            3.48,
            2.33,
            4.38,
            4.09,
            2.52,
            5.19,
            2.39,
            3.66,
            2.29,
            2.88,
        ],
        "minor": [
            6.33,
            2.68,
            3.52,
            5.38,
            2.6,
            3.53,
            2.54,
            4.75,
            3.98,
            2.69,
            3.34,
            3.17,
        ],
    }
    profiles_by_key = {}
    for mode, profile in profiles.items():
        for fifths in range(-5, 7):
            root = (7 * fifths - 3 * (mode == "minor")) % 12
            template = np.roll(profile, root)
            scale = np.isin((np.arange(12) - 7 * fifths) % 12, [0, 2, 4, 5, 7, 9, 11])
            profiles_by_key[fifths, mode] = (
                template - template.mean()
            ) / template.std() + 2 * scale
    return profiles_by_key


PROFILES = _profiles()


def _keys(chroma, per_bar):
    """Split only for a sustained modulation that explains substantially more notes."""
    scales = np.array(list(PROFILES.values()))
    total = chroma.sum(axis=0)
    baseline = (scales @ total).max()
    best = 0.09 * total.sum()
    cut = None
    for i in range(8 * per_bar, len(chroma) - 8 * per_bar + 1, per_bar):
        left = chroma[:i].sum(axis=0)
        improvement = (scales @ left).max() + (scales @ (total - left)).max() - baseline
        if improvement > best:
            cut, best = i, improvement
    if cut is None:
        return *list(PROFILES)[(scales @ total).argmax()], []
    first, first_mode, changes = _keys(chroma[:cut], per_bar)
    fifths, mode, later = _keys(chroma[cut:], per_bar)
    changes.append({"bar": cut // per_bar + 1, "fifths": fifths, "mode": mode})
    changes.extend(dict(c, bar=c["bar"] + cut // per_bar) for c in later)
    return first, first_mode, changes


def _harmonies(strength, meter):
    width = (2 if meter == 4 else meter) * DIV
    # Accumulate the lowest active voice separately, allowing inversions.
    power = np.maximum(strength - 0.19, 0) ** 1.55
    low = power / (1 + 12 * (np.cumsum(power, axis=1) - power))
    chroma = _chroma(power).reshape(-1, width, 12).mean(axis=1)
    bass = _chroma(low).reshape(-1, width, 12).mean(axis=1)
    per_bar = meter * DIV // width
    fifths, mode, changes = _keys(chroma, per_bar)
    signatures = np.full(len(chroma), fifths)
    for change in changes:
        signatures[(change["bar"] - 1) * per_bar :] = change["fifths"]
    outside = ~np.isin(
        (np.arange(12) - 7 * signatures[:, None]) % 12, [0, 2, 4, 5, 7, 9, 11]
    )
    chroma /= np.maximum(chroma.sum(axis=1, keepdims=True), 0.04)
    bass /= np.maximum(bass.sum(axis=1, keepdims=True), 0.04)
    candidates, scores = [], []
    for root in range(12):
        for name, intervals in CHORDS.items():
            pcs = [(root + d) % 12 for d in intervals]
            score = (
                chroma[:, pcs].sum(axis=1)
                + 0.24 * bass[:, root]
                + 0.14 * chroma[:, root]
            )
            score += 0.08 * bass[:, pcs].sum(axis=1)
            score -= 0.045 * outside[:, pcs].sum(axis=1)
            if len(pcs) == 4:
                score -= 0.135
            if name in ("dim", "sus4"):
                score -= 0.085
            candidates.append((root, name, pcs))
            scores.append(score)
    states = _path(np.array(scores).T, 0.135 * (1 - np.eye(len(scores))))
    chords = []
    for i, state in enumerate(states):
        root, name, pcs = candidates[state]
        foot = int(bass[i].argmax())
        if foot not in pcs or bass[i, foot] < 0.44:
            foot = root
        chords.append([i * width % (meter * DIV), root, name, foot])
    return fifths, mode, changes, chords


def reduce_frames(
    title,
    notes,
    onsets,
    *,
    detected=None,
    audio=None,
    harmonics=None,
    structured=False,
    orchestra=None,
    events=None,
    meter=None,
    bpm=None,
    downbeat=None,
):
    edges, meter = grid(
        notes,
        onsets,
        meter=meter,
        bpm=bpm,
        downbeat=downbeat,
        detected=detected,
        audio=audio,
    )
    times = np.interp(
        np.arange((len(edges) - 1) * DIV + 1) / DIV, np.arange(len(edges)), edges
    )
    indices = np.rint(times * FPS).astype(int)
    strength, attacks, peaks = [], [], []
    empty = np.zeros(notes.shape[1])
    for a, b in itertools.pairwise(indices):
        left, right = max(a, 0), min(b, len(notes))
        if left >= right:
            strength.append(empty)
            attacks.append(empty)
            peaks.append(empty)
        else:
            strength.append(notes[left:right].mean(axis=0))
            if harmonics is not None:
                peaks.append(harmonics[left:right].mean(axis=0))
            attacks.append(onsets[max(0, left - 3) : min(right, left + 4)].max(axis=0))
    strength = np.array(strength)
    attacks = np.array(attacks)
    prior = None
    if orchestra is not None:
        from .orchestral import on_grid

        prior, polyphony = on_grid(orchestra, times, strength.shape[1])
        # Let the multi-pitch model inform harmony, bass and moving inner parts.
        strength = 0.45 * strength + 0.55 * polyphony
        tune = _events(prior.argmax(axis=1), strength, attacks)
    elif harmonics is None:
        tune = _melody(strength, attacks)
    else:
        tune = _events(
            _path(*foreground(np.array(peaks), strength, attacks)), strength, attacks
        )
    if not tune:
        raise ValueError("No melody detected")
    fifths, mode, changes, chords = _harmonies(strength, meter)
    length = DIV * meter
    energy = (
        np.maximum(strength - 0.22, 0)
        .reshape(-1, length * strength.shape[1])
        .sum(axis=1)
    )
    energy /= max(np.percentile(energy, 90), 0.01)
    bars = []
    per_bar = 2 if meter == 4 else 1
    for i, level in enumerate(energy):
        harmony = chords[i * per_bar : (i + 1) * per_bar]
        if len(harmony) > 1 and harmony[1][1:] == harmony[0][1:]:
            harmony.pop()
        bars.append(
            {
                "time": round(float(edges[i * meter]), 3),
                "energy": round(min(float(level), 1.0), 2),
                "chords": harmony,
                "melody": [],
                "response": [],
            }
        )
    for t, d, p in tune:
        bars[t // length]["melody"].append([t % length, d, p])
    active_ticks = np.flatnonzero(strength.max(axis=1) > 0.24)
    pickup = int(active_ticks[0]) if active_ticks.size else 0
    sheet = {
        "title": title,
        "pickup": pickup,
        "meter": meter,
        "bpm": round(float(bpm or 60 / np.mean(np.diff(edges))), 1),
        "fifths": fifths,
        "mode": mode,
        "changes": changes,
        "bars": bars,
        "beats": np.round(edges, 5).tolist(),
    }

    if orchestra is not None:
        from .orchestral import timed_parts

        sheet["detected_parts"] = timed_parts(*orchestra, onsets, len(audio) / RATE)
    if events is not None:
        from .consensus import combine

        tune = combine(sheet, events, strength, np.array(peaks))
    if structured or orchestra is not None:
        from .structure import refine

        refine(
            sheet, tune, strength, attacks, np.array(peaks), audio, times, prior=prior
        )
        if audio is not None:
            from .recover import _texture

            lead = [
                (i * length + t, d, p)
                for i, b in enumerate(bars)
                for t, d, p in b["melody"]
            ]
            _texture(sheet, audio, times, strength, attacks, lead)
        return sheet
    # Remove the foreground and its octave doublings to expose moving inner notes.
    inner = strength.copy()
    for t, d, p in tune:
        inner[t : t + d, p % 12 :: 12] = 0
    inner[:, :50] = 0
    response = _melody(inner, attacks, rest=0.29)
    for t, d, p in response:
        bars[t // length]["response"].append([t % length, d, p])
    return sheet


def analyze(
    path,
    *,
    tracker="auto",
    detector="structured",
    recognition=None,
    weights=None,
    **options,
):
    if recognition is not None:
        from .recognition import MODEL, audio_id

        if recognition["model"] != MODEL or recognition["sha256"] != audio_id(path):
            raise ValueError("Recognition file does not match the MP3 or detector")
        if detector == "basic":
            raise ValueError("Use the hybrid detector with recognition events")

    models = None
    if detector == "orchestral":
        try:
            from .networks import DEFAULT_WEIGHTS, load_models
        except ImportError as exc:
            raise ValueError("Install the orchestral extra for this detector") from exc
        models = load_models(weights or DEFAULT_WEIGHTS)
    elif weights is not None:
        raise ValueError("--weights requires --detector orchestral")
    audio = decode(path)
    detected = None
    if tracker != "local" and not options.get("bpm"):
        try:
            from beat_this.inference import Audio2Beats
        except ImportError:
            if tracker == "model":
                raise ValueError(
                    "Install the beats extra for the model tracker"
                ) from None
        else:
            detected = Audio2Beats()(audio, RATE)
    notes, onsets = predict(audio)
    harmonics = harmonic_salience(audio, len(notes)) if detector != "basic" else None
    orchestra = None
    if models is not None:
        from .orchestral import infer

        orchestra = infer(models, audio, notes, onsets, harmonics)
    result = reduce_frames(
        Path(path).stem,
        notes,
        onsets,
        detected=detected,
        audio=audio,
        harmonics=harmonics,
        structured=detector == "structured",
        orchestra=orchestra,
        events=recognition["events"] if recognition else None,
        **options,
    )
    from .recognition import audio_id

    result["audio_sha256"] = audio_id(path)
    result["detector"] = detector
    if recognition:
        result["recognizer"] = recognition["model"]
    result["tracker"] = (
        "fixed" if options.get("bpm") else "model" if detected is not None else "local"
    )
    return result
