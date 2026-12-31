"""Restartable direct acoustic features, independent of any annotated score."""

import hashlib
import tempfile
from pathlib import Path

import numpy as np

from . import audio, score_attacks
from .audio import HOP

CACHE = Path.home() / ".cache/rescore/written/acoustics"


def key(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def path_for(digest):
    model = Path(audio.__file__).parent / "model/nmp.onnx"
    return CACHE / ("v1-"+key(model)[:16]+"-"+digest+".npz")


def prepare(path, signal, digest=None):
    """Cache only model-independent evidence, including the beat tracker's inputs."""
    target = path_for(digest or key(path))
    frames = (len(signal)+HOP-1)//HOP
    if target.is_file():
        try:
            with np.load(target,allow_pickle=False) as z:
                n, a, x = z["notes"], z["attacks"], z["x"]
                if (n.shape==a.shape==(frames,109) and x.shape==((frames+1)//2,76,28)
                        and x.dtype==np.float16 and all(np.isfinite(v).all() for v in (n,a,x))):
                    return n,a,x
        except (ValueError, KeyError, OSError, EOFError):
            pass
    n, a = audio.predict(signal)
    x = score_attacks.acoustics(signal,n,a)
    target.parent.mkdir(exist_ok=True,parents=True)
    with tempfile.NamedTemporaryFile(dir=target.parent,delete=False) as f:
        np.savez(f,notes=n,attacks=a,x=x)
    Path(f.name).replace(target)
    return n,a,x
