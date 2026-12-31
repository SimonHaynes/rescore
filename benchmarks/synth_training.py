"""Build deterministic short FluidSynth clips from SynthSOD training scores.

The archive is read directly; only generated WAV/NPY pairs and a manifest are
written to the requested cache.  The score text is already time aligned, but
the generated MIDI is intentionally reconstructed from its note columns so
that the labels describe exactly what FluidSynth receives.
"""

import argparse
import json
import random
import subprocess
import tempfile
import zipfile
from pathlib import Path

import mido
import numpy as np
import soundfile as sf

ARCHIVE = Path.home() / ".cache/rescore/synthsod/SynthSOD_aligned_scores.zip"
OUTPUT = Path.home() / ".cache/rescore/v9/synthetic"
SOUNDFONT = Path("/usr/share/sounds/sf2/FluidR3_GM.sf2")
EXCLUDED = ("beethoven", "bruckner", "mahler", "mozart", "phenicx")
# Beethoven symphony titles are common in BSED and have no composer metadata.
BSED_TITLES = ("symphony_1_", "symphony_2_", "symphony_c_")


def read_score(stream):
    notes = []
    for line in stream.decode("utf-8").splitlines()[1:]:
        fields = line.split()
        if len(fields) < 4:
            continue
        start, end, pitch, program = (
            float(fields[0]),
            float(fields[1]),
            int(fields[2]),
            int(fields[3]),
        )
        if end > start and pitch >= 0 and 0 <= program <= 127:
            notes.append((start, end, pitch, program))
    return notes


def allowed(name):
    lower = name.lower()
    return not any(token in lower for token in EXCLUDED + BSED_TITLES)


def candidates(z, metadata, duration):
    result = []
    for item in metadata["songs"].values():
        name = item["song_name"]
        if not allowed(name) or item["duration"] < duration:
            continue
        member = f"SynthSOD_aligned_scores/SynthSOD_score_data/{name}.txt"
        if member not in z.namelist():
            continue
        # Keep only archive members here; note arrays are loaded one source at
        # a time during selection to keep peak memory bounded.
        result.append((name, item["duration"], member))
    return result


def make_midi(notes, start, duration):
    """Create a one-track MIDI with millisecond ticks and explicit programs."""
    midi = mido.MidiFile(ticks_per_beat=1000)
    track = mido.MidiTrack()
    midi.tracks.append(track)
    track.append(mido.MetaMessage("set_tempo", tempo=1_000_000, time=0))
    events = []
    for onset, offset, pitch, program in notes:
        if offset <= start or onset >= start + duration:
            continue
        onset, offset = max(onset, start) - start, min(offset, start + duration) - start
        events.extend(((onset, 1, pitch, program), (offset, 0, pitch, program)))
    events.sort(key=lambda event: (event[0], event[1]))
    programs = sorted({e[3] for e in events})
    if len(programs) > 15:
        raise ValueError("clip uses more than 15 melodic programs")
    channels = {
        program: channel
        for program, channel in zip(programs, [*range(9), *range(10, 16)])
    }
    previous_tick = 0
    configured = set()
    for time, kind, pitch, program in events:
        channel = channels[program]
        tick = round(time * 1000)
        if program not in configured:
            track.append(
                mido.Message(
                    "program_change",
                    channel=channel,
                    program=program,
                    time=max(0, tick - previous_tick),
                )
            )
            previous_tick, configured = tick, configured | {program}
        delta = max(0, tick - previous_tick)
        track.append(
            mido.Message(
                "note_on" if kind else "note_off",
                channel=channel,
                note=pitch,
                velocity=80 if kind else 0,
                time=delta,
            )
        )
        previous_tick = tick
    track.append(
        mido.MetaMessage(
            "end_of_track", time=max(0, round(duration * 1000) - previous_tick)
        )
    )
    return midi


def render_clip(midi, wav, duration, soundfont=SOUNDFONT):
    with tempfile.NamedTemporaryFile(suffix=".mid") as temp:
        midi.save(temp.name)
        subprocess.run(
            [
                "fluidsynth",
                "-ni",
                "-r",
                "22050",
                "-F",
                str(wav),
                "-C",
                "0",
                "-R",
                "0",
                str(soundfont),
                temp.name,
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    samples, rate = sf.read(wav, dtype="float32", always_2d=True)
    if rate != 22050:
        raise ValueError(f"FluidSynth output is not 22050 Hz: {wav}")
    # FluidSynth's file writer is stereo even with chorus/reverb disabled.
    # Collapse it explicitly and keep the generated training files mono.
    mono = samples.mean(axis=1)
    target = round(duration * rate)
    if len(mono) < target:
        mono = np.pad(mono, (0, target - len(mono)))
    sf.write(wav, mono[:target], rate, subtype="PCM_16")
    info = sf.info(wav)
    if info.channels != 1:
        raise ValueError(f"FluidSynth output is not mono: {wav}")


def build(
    archive=ARCHIVE,
    output=OUTPUT,
    count=120,
    duration=60.0,
    seed=0,
    soundfont=SOUNDFONT,
):
    if count < 1 or duration <= 0:
        raise ValueError("Need a positive clip count and duration")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    with zipfile.ZipFile(archive) as z:
        metadata = json.loads(
            z.read("SynthSOD_aligned_scores/SynthSOD_metadata_aligned_train.json")
        )
        songs = candidates(z, metadata, duration)
        if not songs:
            raise ValueError("no eligible SynthSOD training songs")
        rng.shuffle(songs)
        selected = []
        # Round-robin sources gives the clips a broad repertoire distribution.
        attempts = 0
        while len(selected) < count:
            attempts += 1
            if attempts > max(10, count):
                raise ValueError(
                    "Insufficient eligible windows in the training partition"
                )
            for name, total, member in songs:
                if len(selected) >= count:
                    break
                notes = read_score(z.read(member))
                max_start = max(0.0, total - duration)
                start = round((rng.random() * max_start) if max_start else 0.0, 6)
                window = [n for n in notes if n[1] > start and n[0] < start + duration]
                if 3 <= len({n[3] for n in window}) <= 15:
                    selected.append((name, total, notes, start))
    manifest = output / "manifest.jsonl"
    with manifest.open("w", encoding="utf-8") as log:
        for index, (name, total, notes, start) in enumerate(selected):
            stem = f"clip_{index:04d}"
            wav, labels = output / f"{stem}.wav", output / f"{stem}.npy"
            window = [
                (max(0.0, a - start), min(b, start + duration) - start, p, program)
                for a, b, p, program in notes
                if b > start and a < start + duration
            ]
            render_clip(make_midi(notes, start, duration), wav, duration, soundfont)
            np.save(labels, np.asarray(window, dtype=np.float32))
            log.write(
                json.dumps(
                    {
                        "file": wav.name,
                        "labels": labels.name,
                        "source": name,
                        "source_duration": total,
                        "start": start,
                        "duration": duration,
                        "sample_rate": 22050,
                        "channels": 1,
                    },
                    sort_keys=True,
                )
                + "\n"
            )
    return manifest


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--archive", type=Path, default=ARCHIVE)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--count", type=int, default=120)
    parser.add_argument("--duration", type=float, default=60.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--soundfont", type=Path, default=SOUNDFONT)
    args = parser.parse_args()
    print(
        build(
            args.archive,
            args.output,
            args.count,
            args.duration,
            args.seed,
            args.soundfont,
        )
    )


if __name__ == "__main__":
    main()
