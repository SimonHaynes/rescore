"""Controlled source separation check using individually rendered MIDI lines."""

import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from rescore.transcriber.audio import RATE, decode
from rescore.transcriber.harmonics import isolate
from rescore.arranger.instruments import PARTS
from benchmarks.render import DEFAULT_SOUNDFONT

ROLES = ("melody", "response", "bass")


def synthesize(sheet, role, key, directory):
    import mido

    path = directory / role
    midi = mido.MidiFile(ticks_per_beat=480)
    track = midi.add_track()
    track.append(mido.Message("program_change", program=PARTS[key].program - 1))
    previous = 0
    for i, bar in enumerate(sheet["bars"]):
        for t, d, p in bar[role]:
            start = 120 * (i * 16 + t)
            track.append(
                mido.Message("note_on", note=p, velocity=80, time=start - previous)
            )
            track.append(mido.Message("note_off", note=p, time=120 * d))
            previous = start + 120 * d
    midi.save(path.with_suffix(".mid"))
    subprocess.run(
        [
            "fluidsynth",
            "-ni",
            "-r",
            str(RATE),
            "-F",
            path.with_suffix(".wav"),
            DEFAULT_SOUNDFONT,
            path.with_suffix(".mid"),
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )
    result = decode(path.with_suffix(".wav"))[: round(sheet["beats"][-1] * RATE)]
    return result * (0.04 / np.std(result))


def si_sdr(estimate, target):
    estimate = estimate.astype(float) - estimate.mean()
    target = target.astype(float) - target.mean()
    projection = target * (target @ estimate) / (target @ target)
    return 10 * np.log10(np.sum(projection**2) / np.sum((estimate - projection) ** 2))


def main():
    # Include moving lines, repeated notes, offbeats and octave doublings.
    bars = []
    for bass, middle, high in [
        (48, 64, 72),
        (45, 64, 76),
        (41, 60, 69),
        (43, 59, 71),
    ] * 2:
        bars.append(
            {
                "melody": [
                    [0, 4, high],
                    [4, 2, high + 2],
                    [6, 2, high],
                    [8, 8, high - 2],
                ],
                "response": [[2, 6, middle], [10, 6, middle - 2]],
                "bass": [[0, 16, bass]],
            }
        )
    sheet = {"meter": 4, "beats": [i / 2 for i in range(33)], "bars": bars}
    with tempfile.TemporaryDirectory() as d:
        for keys in [("fl", "cl", "bn"), ("t1", "hn", "tu"), ("v1", "va", "vc")]:
            stems = {
                role: synthesize(sheet, role, key, Path(d))
                for role, key in zip(ROLES, keys, strict=True)
            }
            mixture = sum(stems.values())
            for role in ROLES:
                stem = isolate(mixture, sheet, role)
                before = si_sdr(mixture, stems[role])
                after = si_sdr(stem, stems[role])
                print(
                    json.dumps(
                        {
                            "players": keys,
                            "role": role,
                            "mix_db": round(before, 2),
                            "separated_db": round(after, 2),
                            "gain_db": round(after - before, 2),
                        }
                    ),
                    flush=True,
                )


if __name__ == "__main__":
    main()
