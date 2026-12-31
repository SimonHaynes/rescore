"""Optional local lead-sheet model. Keep raw events so reviews never require re-inference."""

import hashlib
from pathlib import Path

import soundfile as sf
import soxr

MODEL = "m-a-p/SheetSage2"
REVISION = "fc5537d158e6045d5f45b3410c831fce638ca4c1"


def audio_id(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _windows(model, audio):
    # Reset the autoregressive history regularly. Keep three seconds of
    # context on each side of a join and accept each onset exactly once.
    rate = 24000
    duration = len(audio) / rate
    model.hparams.input_audio_length = model.config.input_audio_length = 36
    start = 0
    while True:
        last = start + 36 >= duration
        result = model.transcribe(
            audio[start * rate : (start + 36) * rate],
            sampling_rate=rate,
            overlap_seconds=0,
            lookahead_seconds=0,
        )
        left = 3 if start else 0
        right = duration - start if last else 33
        for event in result["events"]:
            if left <= event["time"] < right:
                event["time"] += start
                values = event["values"]
                if "timestamp" in values:
                    values["timestamp"] = event["time"]
                for note in values.get("melody", []):
                    note["end_time"] += start
                yield {"time": event["time"], "values": values}
        if last:
            break
        start += 30


def recognize(path, *, full=False):
    try:
        import torch
        from transformers import AutoModel
    except ImportError as exc:
        raise ValueError(
            "SheetSage2 requires uv run --python 3.12 --extra sheetsage rescore ..."
        ) from exc

    # Use the pinned model and code. Its loader checks the hash of the parent MERT model.
    data, rate = sf.read(path, always_2d=True, dtype="float32")
    audio = soxr.resample(data.mean(axis=1), rate, 24000)
    if len(audio) < 4800 or abs(audio).max() < 1e-5:
        raise ValueError("Need at least 0.2 seconds of audible audio")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = (
        AutoModel.from_pretrained(
            MODEL, revision=REVISION, code_revision=REVISION, trust_remote_code=True
        )
        .eval()
        .to(device)
    )
    if full:
        events = model.transcribe(audio, sampling_rate=24000)["events"]
    else:
        events = list(_windows(model, audio))
    return {
        "model": MODEL,
        "revision": REVISION,
        "mode": "full" if full else "segments",
        "sha256": audio_id(path),
        "events": events,
    }
