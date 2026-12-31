"""Frozen Dettato evidence on Rescore's concert-pitch clock."""

import hashlib
import importlib.util
import json
import os
import tempfile
from math import ceil
from pathlib import Path

import numpy as np
import soxr

from .audio import RATE
from .orchestral import STEP

CACHE = Path.home() / ".cache/rescore/v11"
HEADS = ("onset", "frame", "offset", "onset2", "frame2", "offset2")


REVISION = "a0d1e354d282c4ed458b83b287065587979b053e"


def local_weights():
    return (
        Path(os.environ.get("DETTATO_WEIGHTS", CACHE / "weights")).expanduser()
        / "dettato"
    )


def ready():
    """Auto must never trigger a model download."""
    root = local_weights()
    return importlib.util.find_spec("dettato") is not None and all(
        (root / name).is_file() for name in ["config.json", "model.safetensors"]
    )


def assets():
    root = local_weights()
    if ready() or "DETTATO_WEIGHTS" in os.environ:
        return root / "config.json", root / "model.safetensors"
    try:
        from huggingface_hub import hf_hub_download
    except ImportError as exc:
        raise ValueError("Install the pretrained extra to use Dettato") from exc
    return tuple(
        Path(hf_hub_download("kobimusic/dettato", name, revision=REVISION))
        for name in ["config.json", "model.safetensors"]
    )


def load(files=None):
    try:
        from dettato.transcriber.core import Transcriber
        from dettato.transcriber.model import LaneNet
        from safetensors.torch import load_file
    except ImportError as exc:
        raise ValueError("Install the pretrained extra to use Dettato") from exc
    config, weights = files or assets()
    cfg = json.loads(config.read_text())
    model = LaneNet(**cfg["model"])
    model.load_state_dict(load_file(str(weights)))
    return Transcriber(model, cfg["thresholds"], "cpu")


def map_path(audio, files):
    """Address the frozen model output by its inputs, including the decoded audio."""
    key = hashlib.sha256(b"dettato-2.0.1/6s-hop/v1")
    for path in files:
        with path.open("rb") as fp:
            key.update(hashlib.file_digest(fp, "sha256").digest())
    key.update(np.ascontiguousarray(audio, dtype=np.float32))
    return CACHE / "recordings" / (key.hexdigest() + ".npy")


def _commit(dest, result):
    dest.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.NamedTemporaryFile(dir=dest.parent, delete=False) as fp:
        try:
            np.save(fp, result)
            fp.flush()
            os.fsync(fp.fileno())
        except BaseException:
            Path(fp.name).unlink(missing_ok=True)
            raise
    Path(fp.name).replace(dest)


def _checked(path, frames):
    if path.is_file():
        try:
            data = np.load(path, allow_pickle=False, mmap_mode="r")
            if data.shape == (frames, 76, 6) and data.dtype == np.float16:
                if np.isfinite(data).all() and data.min() >= 0 and data.max() <= 1:
                    return data
        except (ValueError, OSError, EOFError, AttributeError):
            pass
    return None


def _resume_maps(net, mono, dest, progress=None):
    """Checkpoint long pieces without moving the 8-second inference windows.

    Each block boundary is on the model's 6-second stride. Keep an extra
    stride of audio on either side for every window that touches the block.
    Resample the entire recording once to avoid phase shifts at the joins.
    """
    chunk = 120 * 16000
    margin = 6 * 16000
    samples_per_frame = 320
    folder = dest.parent / (dest.stem + ".blocks")
    total = ceil(len(mono) / samples_per_frame)
    result = np.empty((total, 76, 6), np.float16)
    for start in range(0, len(mono), chunk):
        end = min(len(mono), start + chunk)
        first, last = start // samples_per_frame, ceil(end / samples_per_frame)
        block = folder / f"{first}-{last}.npy"
        values = _checked(block, last - first) if len(mono) > chunk else None
        if values is None:
            left = max(0, start - margin)
            maps, _ = net.run(mono[left : end + margin], hop_frac=0.75, batch=1)
            offset = (start - left) // samples_per_frame
            span = slice(offset, offset + last - first)
            values = np.stack([maps[k][span, 3:79] for k in HEADS], axis=2)
            values = values.astype(np.float16)
            if not np.isfinite(values).all() or values.min() < 0 or values.max() > 1:
                raise ValueError("Invalid Dettato evidence")
            if len(mono) > chunk:
                _commit(block, values)
        result[first:last] = values
        if progress is not None:
            progress(last, total)
    return result


def cached_evidence(audio, dest):
    """Read a validated final file without resampling the recording again."""
    length = round(len(audio) * 16000 / RATE)
    return _checked(dest, ceil(length / 320))


def cached_maps(audio, *, progress=None):
    """Cache only neural evidence, keyed by audio and both frozen model files."""
    files = assets()
    dest = map_path(audio, files)
    saved = cached_evidence(audio, dest)
    if saved is not None:
        return saved.astype(np.float32)
    mono = soxr.resample(audio, RATE, 16000)
    result = _resume_maps(load(files), mono, dest, progress)
    _commit(dest, result)
    return result.astype(np.float32)


def extract(net, audio):
    """Keep both voices. Use a six-second stride for CPU inference."""
    mono = soxr.resample(audio, RATE, 16000)
    maps, _ = net.run(mono, hop_frac=0.75, batch=1)
    notes = net.notes(maps)
    return np.stack([maps[k][:, 3:79] for k in HEADS], axis=2), notes


def align(maps, n):
    """Linearly interpolate each 20 ms map onto the native analysis grid."""
    pos = np.minimum(np.arange(n) * (STEP / 0.02), len(maps) - 1)
    a = pos.astype(int)
    f = (pos - a).astype(np.float32)[:, None, None]
    return maps[a] * (1 - f) + maps[np.minimum(a + 1, len(maps) - 1)] * f
