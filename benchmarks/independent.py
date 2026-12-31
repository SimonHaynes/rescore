"""Frozen audio-only systems on the four PHENICX anechoic mixtures."""

import json

import numpy as np
import torch

from rescore.transcriber import articulation, attack_window, evidence, listener
from rescore.transcriber.audio import RATE, predict
from rescore.transcriber.harmonics import competition
from rescore.transcriber.networks import load_models, part_probabilities
from rescore.transcriber.orchestral import PART_PITCHES, feature_blocks, features
from rescore.transcriber.salience import harmonic_salience
from rescore.transcriber.transients import transients
from benchmarks import phenicx
from benchmarks.evidence import metrics, pooled
from benchmarks.listener import WORK
from benchmarks.listener_eval import originals, variants


def inputs(models, audio):
    n, o = predict(audio)
    h = harmonic_salience(audio, len(n))
    pitch, partial = [], []
    for args, keep in feature_blocks(audio, n, o, h):
        f = features(*args, PART_PITCHES)
        pitch.append(part_probabilities(models, f)[keep])
        partial.append(f[keep][:, :, articulation.SPECTRAL])
    prob = np.vstack(pitch)
    c = competition(audio, prob[:, :, 0])
    return articulation.inputs(
        prob, n[::2, PART_PITCHES], o[::2, PART_PITCHES], c, np.vstack(partial)
    )


def evaluate(work, models, net, window, params, dense):
    audio, notes = phenicx.load(work)
    estimates = {
        k: []
        for k in ("precise", "listener", "agreement", "union", "combined", "rhythm")
    }
    from rescore.transcriber.orchestral import STEP

    # Use frame-aligned segments with one second of context on both sides.
    for start in range(0, len(audio), 512 * 1152):
        left = max(0, start - 512 * 48)
        y = audio[left : start + 512 * 1200]
        if len(y) < RATE * 0.2:
            continue
        x = inputs(models, y)
        flux = transients(y)
        pred = articulation.predict(net, x)
        t, j, f = evidence.candidates(x, pred, flux)
        old, raw = originals(x, flux, t, j, f, params, window)
        direct, extra = listener.readings(dense, window, x, flux)
        versions = dict(variants(old, raw, direct, extra))
        versions["rhythm"] = evidence.detect(x, pred, y, params, window)
        for key, mask in versions.items():
            t, j = np.nonzero(mask)
            sample = t * 512 + left
            use = (sample >= start) & (sample < min(start + 512 * 1152, len(audio)))
            estimates[key].extend(zip(t[use] + left // 512, j[use], strict=True))
    row = {"notes": notes}
    result = {}
    for k, events in estimates.items():
        t, j = np.asarray(events, dtype=int).reshape(-1, 2).T
        result[k] = metrics(row, t, j)
    assert STEP == 512 / RATE
    return result


def main():
    torch.set_num_threads(1)
    models = load_models()
    net = articulation.load()
    window = attack_window.load()
    params = evidence.load()
    dense = listener.load()
    rows = []
    for work in phenicx.works:
        out = WORK / (work + ".json")
        result = evaluate(work, models, net, window, params, dense)
        out.write_text(json.dumps(result))
        rows.append(result)
        print(
            json.dumps(dict(work=work, **{k: pooled([v]) for k, v in result.items()})),
            flush=True,
        )
    print(
        json.dumps(
            dict(work="all", **{k: pooled([r[k] for r in rows]) for k in rows[0]})
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
