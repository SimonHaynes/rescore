"""Annotated fixed/adaptive separation check on the PHENICX anechoic stems."""

import json
from pathlib import Path

import numpy as np

from rescore.transcriber import adaptive, harmonics
from rescore.transcriber.audio import RATE, decode
from rescore.score.sheet import DIV
from benchmarks.phenicx import _midi, works
from benchmarks.separation import si_sdr

ROOT = Path.home() / ".cache/rescore/phenicx/data/PHENICX-Anechoic"
LIMIT = 25.0
FINE = 0.01  # seconds; score ticks are four per entry in ``beats``
ROLES = {"melody": "violin", "response": "viola", "bass": "doublebass"}


def _load(work):
    audio_dir = ROOT / "audio" / work
    paths = sorted(audio_dir.glob("*.wav"))
    if not paths:
        raise FileNotFoundError(audio_dir)
    stems = {}
    length = round(LIMIT * RATE)
    mix = np.zeros(length, np.float32)
    for path in paths:
        x = decode(path)[:length]
        stems[path.stem] = x
        mix[: len(x)] += x
    peak = float(np.max(np.abs(mix), initial=0))
    gain = 0.8 / peak if peak else 1.0
    return mix * gain, {name: x * gain for name, x in stems.items()}


def _sheet(work):
    # ``harmonics._activity`` interpolates beats at DIV ticks.  A 10 ms beat
    # axis therefore gives a fine, deterministic recording-clock quantisation.
    nbeats = int(np.ceil(LIMIT / FINE)) + 1
    beats = (np.arange(nbeats, dtype=float) * FINE).tolist()
    bars = [
        {"melody": [], "response": [], "bass": []} for _ in range((nbeats + 3) // 4)
    ]
    for role, name in ROLES.items():
        path = ROOT / "annotations" / work / f"{name}.txt"
        for line in path.read_text(encoding="utf-8-sig").splitlines():
            try:
                start, end, note = line.split(",")[:3]
                start, end, pitch = float(start), float(end), _midi(note)
            except (ValueError, TypeError):
                continue
            if pitch is None or end <= 0 or start >= LIMIT or not 24 <= pitch <= 99:
                continue
            start = max(0.0, start)
            end = min(LIMIT, end)
            a = round(start / FINE)
            b = max(a + 1, round(end / FINE))
            bar, tick = divmod(a * DIV, 4 * DIV)
            bars[bar][role].append([tick, (b - a) * DIV, pitch])
    return {"meter": 4, "beats": beats, "bars": bars}


def main():
    rows = []
    for work in works:
        mix, stems = _load(work)
        sheet = _sheet(work)
        for role, prefix in ROLES.items():
            target = sum(
                (
                    np.pad(x, (0, len(mix) - len(x)))
                    for name, x in stems.items()
                    if name.startswith(prefix)
                ),
                np.zeros_like(mix),
            )
            notes = sum(len(bar[role]) for bar in sheet["bars"])
            row = {"work": work, "role": role, "notes": notes}
            if notes == 0 or not np.any(target):
                row["status"] = "no_notes"
                rows.append(row)
                continue
            base = si_sdr(mix, target)
            for name, func in (
                ("fixed", harmonics.isolate),
                ("adaptive", adaptive.isolate),
            ):
                try:
                    estimate = func(mix, sheet, role)
                    row[name] = round(float(si_sdr(estimate, target) - base), 2)
                except ValueError as exc:
                    row[name] = None
                    row[f"{name}_status"] = str(exc)
            row["mix_db"] = round(float(base), 2)
            rows.append(row)
    out = Path(__file__).with_suffix(".jsonl")
    out.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    for row in rows:
        print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
