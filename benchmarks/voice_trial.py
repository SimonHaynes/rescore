"""Check the end-to-end assignment of a known accompaniment on controlled mixtures."""

import json
import tempfile
from copy import deepcopy
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from rescore.transcriber import adaptive, articulation, attack_window, evidence, phrases, recover
from rescore.transcriber.audio import RATE, predict
from rescore.transcriber.networks import load_models, part_probabilities
from rescore.transcriber.orchestral import PART_PITCHES, features
from rescore.transcriber.salience import harmonic_salience
from benchmarks.retention import sheet
from benchmarks.separation import ROLES, synthesize


def events(s, role):
    return {(i * 16 + t, p) for i, b in enumerate(s["bars"]) for t, d, p in b[role]}


def measure(s, ref):
    row = {}
    for role in ("bass", "response"):
        estimates = events(s, role)
        truth = events(ref, role)
        row[role] = {
            "found": len(estimates & truth),
            "reference": len(truth),
            "predicted": len(estimates),
            "f1": round(
                200 * len(estimates & truth) / (len(estimates) + len(truth)), 2
            ),
        }
    return row


def run():
    torch.set_num_threads(1)
    nets = load_models()
    voice = recover.load_voice_model()
    model = articulation.load()
    experts = (evidence.load(), attack_window.load())
    truth = sheet()
    # The acoustic experiment receives no bass or response guide.
    source = deepcopy(truth)
    for b in source["bars"]:
        for role in ("bass", "response"):
            del b[role], b[role + "_support"]
    with tempfile.TemporaryDirectory() as d:
        path = Path(d)
        for keys in [("fl", "cl", "bn"), ("t1", "hn", "tu"), ("v1", "va", "vc")]:
            stems = np.stack(
                [
                    synthesize(truth, role, key, path)
                    for role, key in zip(ROLES, keys, strict=True)
                ]
            )
            stereo = stems.T @ np.array([[1, 1], [1.4, 0.6], [0.7, 1.3]], np.float32)
            sf.write(path / "mix.wav", stereo, RATE, subtype="FLOAT")
            pan = phrases.spatial(path / "mix.wav", recover._grid(source))
            audio = stereo.mean(1)
            n, o = predict(audio)
            x = features(audio, n, o, harmonic_salience(audio, len(n)), PART_PITCHES)
            prob = part_probabilities(nets, x)
            spectral = x[:, :, articulation.SPECTRAL]
            remaining = predict(adaptive.isolate(audio, source, "accompaniment"))[0]
            row = {"players": keys}
            for name, mode, image, residual in [
                ("sequential", "sequential", None, None),
                ("joint", "joint", None, None),
                ("stereo", "joint", pan, None),
                ("residual", "joint", pan, remaining),
                ("consensus", "consensus", pan, remaining),
            ]:
                result = recover.recover_frames(
                    deepcopy(source),
                    audio,
                    n,
                    o,
                    prob,
                    voice,
                    articulation=model,
                    spectral=spectral,
                    specialists=experts,
                    voices_mode=mode,
                    pan=image,
                    residual=residual,
                )
                row[name] = measure(result, truth)
            print(json.dumps(row), flush=True)


if __name__ == "__main__":
    run()
