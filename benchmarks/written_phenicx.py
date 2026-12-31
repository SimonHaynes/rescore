"""Evaluate the packaged written-score model on cached PHENICX mixtures."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import re
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf
from threadpoolctl import threadpool_limits

from rescore.transcriber import written
from rescore.transcriber.score_parts import NAMES
from benchmarks import part_data, phenicx, written_eval
from benchmarks.written_parts import part_metrics

DEFAULT_WEIGHTS = Path("output/written/models/dev-v4.npz")
V11_CACHE = Path.home() / ".cache/rescore/v11"
EVIDENCE_CACHE = Path.home() / ".cache/rescore/written/phenicx-evidence-v1"
INSTRUMENT_BY_PROGRAM = {
    40: "violin",
    41: "viola",
    42: "cello",
    43: "contrabass",
    56: "trumpet",
    60: "horn",
    68: "oboe",
    70: "bassoon",
    71: "clarinet",
    73: "flute",
}


def _identity_key(work, notes, maps, x, mix, weights):
    """Fingerprint the exact unlabelled candidate and feature inputs."""
    digest = hashlib.sha256()
    digest.update(work.encode())
    digest.update(Path(weights).read_bytes())
    digest.update(np.ascontiguousarray(maps).tobytes())
    digest.update(np.ascontiguousarray(x).tobytes())
    digest.update(np.ascontiguousarray(mix).tobytes())
    for note in notes:
        identity = (
            int(note["frame"]),
            int(note["pitch"]),
            float(note["start"]).hex(),
            float(note["end"]).hex(),
            float(note["odds"]).hex(),
        )
        digest.update(json.dumps(identity, separators=(",", ":")).encode())
    return digest.hexdigest()


def _likelihood(work, notes, maps, x, mix, model, weights):
    """Cache model evidence under exact candidates and acoustic inputs."""
    if not notes:
        return np.empty((0, len(NAMES)), dtype=np.float32)
    key = _identity_key(work, notes, maps, x, mix, weights)
    path = EVIDENCE_CACHE / f"{key}.npz"
    if path.is_file():
        with np.load(path, allow_pickle=False) as archive:
            evidence = archive["likelihood"].astype(np.float32)
        if evidence.shape == (len(notes), len(NAMES)):
            return evidence

    audio_buffer = io.BytesIO()
    sf.write(audio_buffer, mix, 22050, format="WAV", subtype="FLOAT")
    audio_buffer.seek(0)
    evidence = written.instrument_evidence(
        notes, maps, x, model["parts"], path=audio_buffer
    ).astype(np.float32)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".npz", delete=False) as tmp:
        temp_path = Path(tmp.name)
        np.savez_compressed(tmp, likelihood=evidence)
    os.replace(temp_path, path)
    return evidence


def _reference_events(reference):
    events = []
    for part in reference["parts"]:
        instrument = INSTRUMENT_BY_PROGRAM[part["program"]]
        for start, end, pitch, _ in part["notes"]:
            events.append({
                "start": float(start),
                "end": float(end),
                "pitch": int(pitch),
                "part": part["name"],
                "instrument": instrument,
            })
    return events


def _estimate_events(named):
    events = []
    for part_index, (instrument, notes) in enumerate(written._staves(named, None)):
        part_name = f"{instrument}:{part_index}"
        for note in notes:
            events.append({
                "start": float(note["start"]),
                "end": float(note["end"]),
                "pitch": int(note["pitch"]),
                "part": part_name,
                "instrument": instrument,
            })
    return events


def evaluate(weights=DEFAULT_WEIGHTS, tag="dev-v4"):
    weights = Path(weights)
    if not weights.is_file():
        raise FileNotFoundError(weights)
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", tag):
        raise ValueError("tag may contain only letters, digits, dot, underscore, and dash")
    model = written.load(weights)
    results = {}
    with threadpool_limits(limits=1):
        for work in phenicx.works:
            mix, _, reference = part_data.phenicx(work)
            ref_events = _reference_events(reference)
            cache_path = V11_CACHE / f"{work}.npz"
            with np.load(cache_path, allow_pickle=False) as archive:
                maps = archive["maps"].astype(np.float32)
                x = archive["x"].astype(np.float32)
                frozen_starts = [
                    (float(start), int(pitch))
                    for start, pitch in zip(archive["onset"], archive["pitch"], strict=True)
                    if 24 <= int(pitch) <= 99
                ]

            # Inference uses only the audio-derived caches and packaged models.
            notes = written.hear(maps, x, model)
            current_starts = [
                (float(note["start"]), int(note["pitch"]))
                for note in notes
                if 24 <= int(note["pitch"]) <= 99
            ]
            likelihood = _likelihood(work, notes, maps, x, mix, model, weights)
            named = written.attribute(
                notes,
                likelihood,
                strength=float(model["config"]["continuity"]),
                doubling=float(model["config"]["doubling"]),
            )
            estimate_events = _estimate_events(named)
            attributed = part_metrics(ref_events, estimate_events)
            results[work] = {
                "frozen_onset_f1": round(
                    float(written_eval.attack_metrics(ref_events, frozen_starts)["f1"]), 3
                ),
                "current_onset_f1": round(
                    float(written_eval.attack_metrics(ref_events, current_starts)["f1"]), 3
                ),
                "family_f1": round(float(attributed["family_f1"]), 3),
                "instrument_f1": round(float(attributed["instrument_f1"]), 3),
                "part_f1": round(float(attributed["part_f1"]), 3),
            }
            print(json.dumps({work: results[work]}), flush=True)

    keys = tuple(next(iter(results.values())))
    summary = {
        key: round(float(np.mean([row[key] for row in results.values()])), 3)
        for key in keys
    }
    payload = {
        "model": str(weights),
        "metric_definitions": {
            "frozen_onset_f1": "Unique exact (seconds, concert-MIDI-pitch) sets; one-to-one same-pitch onset matching within 50 ms; F1 denominator includes reference and prediction set sizes.",
            "current_onset_f1": "Same unique-set and 50 ms metric, before instrument attribution or doubling.",
            "family_f1": "Micro F1 over one-to-one exact-pitch onset matches within strings/woodwind/brass/percussion/other.",
            "instrument_f1": "Micro F1 over one-to-one exact-pitch onset matches within normalized instrument labels; player-number suffixes ignored.",
            "part_f1": "Micro F1 after one-to-one Hungarian assignment of whole parts by their exact-pitch onset matches.",
            "pitch_normalization": "Concert MIDI values are compared exactly; no octave transposition is applied.",
        },
        "works": results,
        "macro_mean": summary,
    }
    output = Path("output/written") / f"phenicx-{tag}.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"macro_mean": summary, "output": str(output)}), flush=True)
    return payload


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    parser.add_argument("--tag", default="dev-v4")
    args = parser.parse_args()
    evaluate(args.weights, args.tag)


if __name__ == "__main__":
    main()
