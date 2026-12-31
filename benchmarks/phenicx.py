"""Local mixture loader for the PHENICX-Anechoic examples."""

import re
from pathlib import Path

import numpy as np

from rescore.transcriber.audio import decode

works = ("beethoven", "bruckner", "mahler", "mozart")
_NAMES = {
    n: i
    for i, n in enumerate(
        ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")
    )
}


def _midi(s):
    m = re.fullmatch(r"([A-G])([#b]?)(-?\d+)", s.strip())
    if not m:
        return None
    n = _NAMES[m.group(1)] + (
        1 if m.group(2) == "#" else -1 if m.group(2) == "b" else 0
    )
    return 12 * (int(m.group(3)) + 1) + n


def load(work, root=None):
    if work not in works:
        raise ValueError(f"work must be one of {works}")
    base = Path(root or Path.home() / ".cache/rescore/phenicx/data/PHENICX-Anechoic")
    audio = base / "audio" / work
    stems = sorted(audio.glob("*.wav"))
    if not stems:
        raise FileNotFoundError(audio)
    mix = np.zeros(0, np.float32)
    for p in stems:
        x = decode(p)
        if len(x) > len(mix):
            mix = np.pad(mix, (0, len(x) - len(mix)))
        mix[: len(x)] += x
    peak = float(np.max(np.abs(mix), initial=0))
    if peak:
        mix *= np.float32(0.8 / peak)
    ann = []
    for p in sorted((base / "annotations" / work).glob("*.txt")):
        if p.stem.endswith("_o"):
            continue
        for line in p.read_text(encoding="utf-8-sig").splitlines():
            try:
                a, b, note = line.split(",")[:3]
                midi = _midi(note)
            except ValueError:
                continue
            if midi is not None and 24 <= midi <= 99:
                ann.append((float(a), float(b), midi))
    return mix.astype(np.float32), ann
