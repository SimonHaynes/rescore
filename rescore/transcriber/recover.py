"""Re-estimate accompaniment and groove on the existing, editable melody grid."""

import itertools
from pathlib import Path

import numpy as np
from scipy.ndimage import maximum_filter1d, uniform_filter1d

from .audio import HOP, RATE, decode, predict
from .harmonics import competition
from .orchestral import PART_PITCHES, STEP, feature_blocks, features
from .salience import harmonic_salience
from .structure import _support, partials
from ..score.sheet import CHORDS, DIV


def _grid(sheet):
    beats = sheet["beats"]
    if len(beats) != len(sheet["bars"]) * sheet["meter"] + 1 or np.any(
        np.diff(beats) <= 0
    ):
        raise ValueError(
            "Recovery requires one increasing beat grid for the whole sheet"
        )
    return np.interp(
        np.arange((len(beats) - 1) * DIV + 1) / DIV, np.arange(len(beats)), beats
    )


def _texture(sheet, audio, times, notes, attacks, lead):
    """Estimate recurring accompaniment accents separately from melodic attacks."""
    width = sheet["meter"] * DIV
    change = np.maximum(notes - np.roll(notes, 1, axis=0), 0)
    change[0] = notes[0]
    strength = 0.7 * change + 0.3 * notes * np.maximum(attacks - 0.22, 0)
    for t, d, p in lead:
        strength[t : t + d, p % 12 :: 12] = 0
    # Actual loudness complements pitch count, which can favour dense but quiet bars.
    energy = []
    for a, b in itertools.pairwise(times[::width]):
        block = audio[max(0, round(a * RATE)) : max(0, round(b * RATE))]
        energy.append(np.sqrt(np.mean(block**2)) if len(block) else 0.0)
    scale = max(np.percentile(energy, 90), 1e-6)
    accents = strength.sum(axis=1).reshape(-1, width)
    accents /= np.maximum(accents.max(axis=1, keepdims=True), 0.15)
    # Pool neighbouring bars without translating an attack to a different beat.
    pooled = uniform_filter1d(accents, 7, axis=0, mode="nearest")
    density = (notes > 0.42).sum(axis=1).reshape(-1, width).mean(axis=1)
    for i, bar in enumerate(sheet["bars"]):
        local = 0.7 * pooled[i] + 0.3 * accents[i]
        bar["texture"] = {
            "accents": local.round(3).tolist(),
            "density": round(float(density[i]), 2),
            "level": round(float(min(1, np.sqrt(energy[i] / scale))), 3),
        }


def blend_pitches(prior, prediction):
    """Balance recall from the original net with timing from the role model."""
    pooled = 0.5 * prior + 0.5 * prediction[:, :, 0]
    return np.stack((pooled, prediction[:, :, 1], prediction[:, :, 2]), axis=-1)


def blend_roles(voices):
    """Share pitch evidence with the two role estimates on the supplied clock."""
    pooled, low, middle = voices.transpose(2, 0, 1)
    return pooled, 0.7 * low + 0.3 * pooled, 0.56 * middle + 0.44 * pooled


def attack_grid(events, times):
    """Map attacks to their nearest subdivision, favouring strong beats in close calls."""
    out = np.zeros((len(times) - 1, 109), np.float32)
    for start, _, p, confidence in events:
        if not times[0] <= start < times[-1]:
            continue
        right = int(np.searchsorted(times, start))

        def cost(t, start=start):
            scale = times[min(t + 1, len(times) - 1)] - times[max(t - 1, 0)]
            return abs(times[t] - start) + (0, 0.055, 0.02, 0.055)[t % DIV] * scale

        tick = min((max(0, right - 1), right), key=cost)
        if tick < len(out):
            out[tick, p] = max(out[tick, p], confidence)
    return out


def recover_frames(
    sheet,
    audio,
    n,
    o,
    prob,
    net,
    *,
    articulation=None,
    spectral=None,
    specialists=None,
    rhythm=True,
    second=None,
    conductor_model=None,
    fusion_model=None,
    score_notes=None,
    voices_mode="sequential",
    pan=None,
    residual=None,
):
    """Preserve the beat grid, chords, tune and editorial decisions. Update support only."""
    from .networks import context_features, voice_probabilities

    times = _grid(sheet)
    width = sheet["meter"] * DIV
    if times[0] >= len(audio) / RATE or times[-1] <= 0:
        raise ValueError("Sheet has no overlap with audio")
    prior = prob[:, :, 0]
    c = competition(audio, prior)
    x = context_features(prior, n[::2, PART_PITCHES], o[::2, PART_PITCHES], c)
    pred = blend_pitches(prior, voice_probabilities(net, x))
    sheet.pop("score_guide", None)
    learned = None
    if articulation is not None:
        from . import articulation as art

        xx = art.inputs(prob, n[::2, PART_PITCHES], o[::2, PART_PITCHES], c, spectral)
        model = art.predict(articulation, xx)
        pred = art.combine(pred, model)
        if fusion_model is not None:
            from . import onset_fusion

            selected = onset_fusion.analyze(fusion_model, xx, audio)
        elif conductor_model is not None:
            from . import conductor

            selected = conductor.analyze(conductor_model, xx, audio)
        elif specialists is None:
            selected = art.peaks(model, prior)
        else:
            from . import evidence

            selected = evidence.detect(
                xx, model, audio, *specialists, rhythm=rhythm, second=second
            )
        if score_notes is not None:
            from .score_guide import guide_attacks

            selected, sheet["score_guide"] = guide_attacks(score_notes, model, selected)
        events = art.events(model, pred[:, :, 0], selected, len(audio) / RATE)
        sheet.setdefault("detected_parts", {})["attacks"] = events
        learned = attack_grid(events, times)
        if any(m is not None for m in (specialists, conductor_model, fusion_model)):
            # An accepted attack gets the same transition bonus range as v7.
            # Its original mixture score remains available in detected_parts.
            present = learned > 0
            learned[present] = 0.64 + 0.36 * learned[present]
    elif "detected_parts" in sheet:
        sheet["detected_parts"].pop("attacks", None)
    nt = len(times) - 1
    voices = np.zeros((nt, 109, 3), np.float32)
    attacks = np.zeros((nt, 109), np.float32)
    at = maximum_filter1d(o, 7, axis=0)
    for i, (a, b) in enumerate(itertools.pairwise(times)):
        lo, hi = max(0, round(a / STEP)), min(len(pred), round(b / STEP))
        if hi > lo:
            voices[i, PART_PITCHES] = pred[lo:hi].mean(axis=0)
            attacks[i] = at[max(0, round(a * RATE / HOP))]
    if learned is not None:
        attacks = np.maximum(0.75 * attacks, learned)
    lead = [
        (i * width + t, d, p)
        for i, b in enumerate(sheet["bars"])
        for t, d, p in b["melody"]
    ]
    tones = np.zeros((nt, 12))
    for i, bar in enumerate(sheet["bars"]):
        for t, root, name, _ in bar["chords"]:
            tones[i * width + t : (i + 1) * width] = np.isin(
                (np.arange(12) - root) % 12, CHORDS[name]
            )
    timbre = partials(audio, times, 109)
    pooled, bass_input, inner_input = blend_roles(voices)
    bass = _support(
        bass_input, attacks, width, timbre, [lead], tones, bass=True, learned=learned
    )
    inner = _support(
        inner_input, attacks, width, timbre, [lead, bass], tones, learned=learned
    )
    if voices_mode in ("joint", "consensus"):
        from .phrases import consensus, joint, related_bars

        if residual is not None:
            # An extra reading after soft melody subtraction can support a
            # quiet note only if it also has evidence in the original mix.
            for i, (a, b) in enumerate(itertools.pairwise(times)):
                start = max(0, round(a * RATE / HOP))
                stop = min(len(residual), round(b * RATE / HOP))
                if start >= stop:
                    continue
                support = residual[start:stop].mean(axis=0)
                for line in (bass_input, inner_input):
                    line[i] += (
                        0.22 * np.maximum(support - line[i], 0) * (line[i] > 0.16)
                    )
        original = (bass, inner)
        alignment = related_bars(pooled, width)
        bass, inner = joint(
            bass_input,
            inner_input,
            attacks,
            lead,
            tones,
            width,
            timbre,
            (bass, inner),
            pan=pan,
            alignment=alignment,
        )
        if voices_mode == "consensus":
            bass, inner = (
                consensus(old, new, attacks, width)
                for old, new in zip(original, (bass, inner), strict=True)
            )
        sheet["phrase_tracking"] = {
            "mode": voices_mode,
            "related_bars": int((alignment[2] > 0).sum()),
            "stereo": pan is not None,
            "residual": residual is not None,
        }
    else:
        sheet.pop("phrase_tracking", None)
    _texture(sheet, audio, times, pooled, attacks, lead)
    for key, line, support in (
        ("bass", bass, bass_input),
        ("response", inner, inner_input),
    ):
        for bar in sheet["bars"]:
            bar[key] = []
            bar[key + "_support"] = []
        for t, d, p in line:
            bar = sheet["bars"][t // width]
            bar[key].append([t % width, d, p])
            bar[key + "_support"].append(round(float(support[t : t + d, p].mean()), 3))
    sheet["accompaniment"] = (
        "articulation" if learned is not None else "harmonic-voices"
    )
    if specialists is not None:
        sheet["accompaniment"] = "specialists" if rhythm else "precise"
    if second is not None:
        sheet["accompaniment"] = "agreement"
    if conductor_model is not None:
        sheet["accompaniment"] = "conductor"
    if fusion_model is not None:
        sheet["accompaniment"] = "transfer"
    return sheet


def load_voice_model(path=Path("data/voices.safetensors")):
    from safetensors.torch import load_file

    from .networks import VoiceNet

    if not path.is_file():
        raise ValueError(
            "Missing voice model. Run python -m benchmarks.voices with the research extra"
        )
    net = VoiceNet()
    net.load_state_dict(load_file(str(path)))
    return net.eval()


def recover(
    sheet,
    path,
    *,
    attacks="auto",
    voices_mode="sequential",
    residual=False,
    score_midi=None,
):
    try:
        from .networks import load_models, part_probabilities
    except ImportError as exc:
        raise ValueError(
            "Install the orchestral extra to recover accompaniment"
        ) from exc
    from . import articulation as art
    from . import attack_window, evidence
    from .recognition import audio_id

    if voices_mode not in ("sequential", "joint", "consensus") or (
        residual and voices_mode == "sequential"
    ):
        raise ValueError("Use --voices joint or consensus for residual analysis")
    models = load_models()
    specialists = None
    second = None
    conductor_model = None
    fusion_model = None
    if attacks == "auto":
        from . import onset_fusion, pretrained

        if (
            art.WEIGHTS.is_file()
            and onset_fusion.WEIGHTS.is_file()
            and pretrained.ready()
        ):
            attacks = "transfer"
    if attacks == "transfer":
        from . import onset_fusion

        fusion_model = onset_fusion.load()
    if attacks == "conductor":
        from . import conductor

        conductor_model = conductor.load()
    if attacks == "agreement":
        from . import listener

        if not listener.WEIGHTS.is_file():
            raise ValueError(
                "Train the second detector with python -m benchmarks.listener"
            )
        second = listener.load()
    available = all(
        p.is_file() for p in (evidence.WEIGHTS, attack_window.WEIGHTS, art.WEIGHTS)
    )
    if attacks in ("specialists", "precise", "agreement") or (
        attacks == "auto" and available
    ):
        if not available:
            raise ValueError(
                "Run the version 8 training steps in RESEARCH.md to install the specialist models"
            )
        specialists = (evidence.load(), attack_window.load())
    use_articulation = attacks in (
        "learned",
        "conductor",
        "transfer",
        "specialists",
        "precise",
        "agreement",
    ) or (attacks == "auto" and art.WEIGHTS.is_file())
    score_notes = None
    if score_midi is not None:
        if not use_articulation:
            raise ValueError("Score assistance requires a learned attack detector")
        from .score_guide import midi_notes

        score_notes = midi_notes(score_midi)
    model = art.load() if use_articulation else None
    net = load_voice_model()
    audio = decode(path)
    n, o = predict(audio)
    h = harmonic_salience(audio, len(n))
    blocks, spectral = [], []
    for inputs, keep in feature_blocks(audio, n, o, h):
        x = features(*inputs, PART_PITCHES)
        blocks.append(part_probabilities(models, x)[keep])
        if use_articulation:
            spectral.append(x[keep][:, :, art.SPECTRAL])
    sheet["audio_sha256"] = audio_id(path)
    pan = remaining = None
    if voices_mode in ("joint", "consensus"):
        from .phrases import spatial

        pan = spatial(path, _grid(sheet))
        if residual:
            from .adaptive import isolate

            remaining = predict(isolate(audio, sheet, "accompaniment"))[0]
    return recover_frames(
        sheet,
        audio,
        n,
        o,
        np.vstack(blocks),
        net,
        articulation=model,
        specialists=specialists,
        rhythm=attacks not in ("precise", "agreement"),
        second=second,
        conductor_model=conductor_model,
        fusion_model=fusion_model,
        score_notes=score_notes,
        voices_mode=voices_mode,
        residual=remaining,
        pan=pan,
        spectral=np.vstack(spectral) if spectral else None,
    )
