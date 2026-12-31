"""Test a fixed harmonic/percussive split on the four development passages."""

import json

import numpy as np
import torch
from scipy.ndimage import maximum_filter1d

from rescore.transcriber import articulation, attack_window, evidence
from rescore.transcriber.audio import RATE, decode
from rescore.transcriber.networks import load_models
from rescore.transcriber.transients import transients
from benchmarks import boundaries, bsed
from benchmarks.articulation import CACHE, ROOT, validation
from benchmarks.evidence import OUT, metrics, pooled, read
from benchmarks.independent import inputs
from benchmarks.listener_eval import originals
from benchmarks.preprocess import _events, hpss


def basic(audio, notes):
    ref = [(a, p) for a, b, p in notes]
    pred = [(i / RATE, p) for i, p in _events(audio) if 24 <= p <= 99]
    h, n, k = boundaries.timed_counts(ref, pred)
    return {
        "precision": h / max(1, k),
        "recall": h / max(1, n),
        "f1": 2 * h / max(1, n + k),
    }


def run():
    torch.set_num_threads(2)
    models = load_models()
    net = articulation.load(CACHE / "dev.safetensors")
    window = attack_window.load(OUT / "window-dev.safetensors")
    params = evidence.load(OUT / "dev.npz")
    rows = []
    for path in bsed.recordings(ROOT):
        if not validation(path):
            continue
        row = read(path)
        mix = decode(path)
        harmonic, remainder = hpss(mix)
        np.testing.assert_allclose(harmonic + remainder, mix, atol=1e-5)
        with np.load(CACHE / (path.stem + ".npz")) as z:
            x = z["x"]
        flux = np.load(OUT / (path.stem + ".npy"))
        orig, raw = originals(x, flux, row["t"], row["j"], row["f"], params, window)
        y = inputs(models, harmonic)
        filtered_flux = transients(harmonic)
        pred = articulation.predict(net, y)
        filtered, weak = originals(
            y,
            filtered_flux,
            *evidence.candidates(y, pred, filtered_flux),
            params,
            window,
        )
        variants = {
            "original": orig,
            "harmonic": filtered,
            "corroborated": orig * (maximum_filter1d(weak, 5, axis=0) > 0),
            "recovered": (orig > 0)
            | (
                (filtered > 0)
                & (maximum_filter1d(raw, 5, axis=0) > 0)
                & (maximum_filter1d(orig, 7, axis=0) == 0)
            ),
        }
        result = {k: metrics(row, *np.nonzero(v)) for k, v in variants.items()}
        result["basic"] = basic(mix, row["notes"])
        result["basic_harmonic"] = basic(harmonic, row["notes"])
        rows.append((path, result))
        print(
            json.dumps(
                dict(clip=path.stem, **{k: pooled([v]) for k, v in result.items()})
            ),
            flush=True,
        )
    for key in ["all", "concert", "03", "04", "15", "16"]:
        subset = [
            r
            for p, r in rows
            if key == "all"
            or (key == "concert" and not p.stem.endswith("_Synth"))
            or p.stem[5:7] == key
        ]
        print(
            json.dumps(
                dict(
                    group=key,
                    n=len(subset),
                    **{k: pooled([r[k] for r in subset]) for k in subset[0]},
                )
            )
        )


if __name__ == "__main__":
    run()
