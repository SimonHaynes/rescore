#!/usr/bin/env python3
"""Render rescore score JSON files to sibling MP3 performance previews."""

from __future__ import annotations

import argparse
import json
import subprocess
import tempfile
from pathlib import Path

import mido

from rescore.arranger.instruments import PARTS

PPQ = 480
DEFAULT_SOUNDFONT = "/usr/share/sounds/sf2/FluidR3_GM.sf2"


def render(score_path: Path, soundfont: Path = Path(DEFAULT_SOUNDFONT)) -> Path:
    score_path = score_path.resolve()
    if not score_path.parent.name.endswith(".work"):
        raise ValueError(f"{score_path}: expected score under a *.work directory")
    out = (
        score_path.parent.parent / f"{score_path.parent.name.removesuffix('.work')}.mp3"
    )
    if out.exists():
        raise FileExistsError(f"refusing to overwrite {out}")
    score = json.loads(score_path.read_text())
    sheet_path = score_path.parent / "sheet.json"
    sheet = json.loads(sheet_path.read_text()) if sheet_path.exists() else {}
    plan_path = score_path.parent / "plan.json"
    plan = json.loads(plan_path.read_text()) if plan_path.exists() else {}
    beat_durations = score.get("beat_durations", [])
    sections = plan.get("sections", [])
    bars = sheet.get("bars", [])
    meter = int(score["meter"])
    parts = score["parts"]
    mid = mido.MidiFile(type=1, ticks_per_beat=PPQ)

    meta = mido.MidiTrack()
    mid.tracks.append(meta)
    meta.append(
        mido.MetaMessage("time_signature", numerator=meter, denominator=4, time=0)
    )
    # MIDI tempo changes at each performed beat; note ticks remain score-relative.
    if beat_durations:
        for i, duration in enumerate(beat_durations):
            meta.append(
                mido.MetaMessage(
                    "set_tempo",
                    tempo=round(duration * 1_000_000),
                    time=0 if i == 0 else PPQ,
                )
            )
    else:
        meta.append(
            mido.MetaMessage(
                "set_tempo", tempo=mido.bpm2tempo(float(score["bpm"])), time=0
            )
        )
    meta.append(mido.MetaMessage("end_of_track", time=0))

    channels = [c for c in range(16) if c != 9]
    for ix, key in enumerate(k for k in parts if k in PARTS):
        channel = channels[ix]
        player = PARTS[key]
        track = mido.MidiTrack()
        mid.tracks.append(track)
        track.append(
            mido.Message(
                "program_change", channel=channel, program=player.program - 1, time=0
            )
        )
        track.append(
            mido.Message(
                "control_change", channel=channel, control=91, value=28, time=0
            )
        )
        track.append(
            mido.Message(
                "control_change", channel=channel, control=93, value=12, time=0
            )
        )
        events = []
        part = parts[key]
        marks = part.get("marks", [])
        detached = set(part.get("detached", []))
        for start, dur, pitch in part.get("notes", []):
            if dur <= 0:
                continue
            bar_ix = max(0, int(start // (meter * 4)))
            bar = bar_ix + 1
            section = next(
                (s for s in reversed(sections) if int(s.get("bar", 1)) <= bar), {}
            )
            lead = section.get("roles", {}).get(key, "") == "lead"
            dynamic = next((m for at, m in reversed(marks) if at <= start), "mp")
            base = {"p": 46, "mp": 56, "mf": 68, "f": 79}.get(dynamic, 56)
            energy = (
                float(bars[bar_ix].get("energy", 0.75)) if bar_ix < len(bars) else 0.75
            )
            energy_adjust = round(max(-5, min(5, (energy - 0.75) * 12)))
            velocity = max(
                1,
                min(
                    127,
                    base
                    + (
                        16
                        if lead
                        else -6
                        if score.get("ensemble") == "orchestra"
                        else -2
                    )
                    + energy_adjust,
                ),
            )
            gate = 0.55 if start in detached else (0.94 if dur <= 2 else 0.99)
            on = round(float(start) * PPQ / 4)
            off = round((float(start) + float(dur) * gate) * PPQ / 4)
            events.extend(
                [(on, 1, int(pitch), velocity), (max(on + 1, off), 0, int(pitch), 0)]
            )
        events.sort(key=lambda e: (e[0], e[1]))
        prev = 0
        for tick, on, pitch, vel in events:
            track.append(
                mido.Message(
                    "note_on" if on else "note_off",
                    channel=channel,
                    note=pitch,
                    velocity=vel,
                    time=tick - prev,
                )
            )
            prev = tick
        track.append(mido.MetaMessage("end_of_track", time=0))

    if not soundfont.is_file():
        raise FileNotFoundError(f"soundfont not found: {soundfont}")
    with tempfile.TemporaryDirectory(prefix="rescore-render-") as td:
        midi = Path(td) / "performance.mid"
        wav = Path(td) / "performance.wav"
        mid.save(midi)
        subprocess.run(
            [
                "fluidsynth",
                "-ni",
                "-r",
                "44100",
                "-g",
                "0.55",
                "-F",
                str(wav),
                str(soundfont),
                str(midi),
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )
        subprocess.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-y",
                "-i",
                str(wav),
                "-af",
                "loudnorm=I=-17:TP=-1.5:LRA=12",
                "-ar",
                "44100",
                "-codec:a",
                "libmp3lame",
                "-q:a",
                "3",
                str(out),
            ],
            check=True,
        )
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("scores", nargs="+", type=Path)
    parser.add_argument("--soundfont", type=Path, default=Path(DEFAULT_SOUNDFONT))
    args = parser.parse_args()
    for score in args.scores:
        print(render(score, args.soundfont))


if __name__ == "__main__":
    main()
