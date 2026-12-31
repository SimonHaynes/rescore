"""Multi-part references: PHENICX mixtures and FluidSynth renders of scores."""

import argparse
import gzip
import hashlib
import json
import re
import subprocess
import tempfile
from pathlib import Path

import mido
import numpy as np
import soundfile as sf
import soxr

from rescore.transcriber.audio import RATE
from benchmarks import phenicx as _phenicx
from benchmarks.part_metrics import family

CACHE = Path.home() / ".cache/rescore"
PHENICX = CACHE / "phenicx/data/PHENICX-Anechoic"
SOUNDFONT = Path("/usr/share/sounds/sf2/FluidR3_GM.sf2")
SYNTH_RATE = 44100
SECONDS = 75.0
PROGRAMS = {
    "violin": 40,
    "viola": 41,
    "cello": 42,
    "doublebass": 43,
    "trumpet": 56,
    "horn": 60,
    "oboe": 68,
    "bassoon": 70,
    "clarinet": 71,
    "flute": 73,
}
STRATA = ((3, 4), (5, 6), (7, 10))


def _part(name, program, notes):
    return {
        "name": name,
        "program": program,
        "family": family(program),
        "notes": notes,
    }


def phenicx(work, root=None):
    """(mono mix at 22050 Hz, None, reference), one part per annotation file."""
    base = Path(root or PHENICX)
    mix, _ = _phenicx.load(work, base)
    parts = []
    for path in sorted((base / "annotations" / work).glob("*.txt")):
        if path.stem.endswith("_o"):
            continue
        notes = []
        for line in path.read_text(encoding="utf-8-sig").splitlines():
            try:
                a, b, name = line.split(",")[:3]
                start, end, midi = float(a), float(b), _phenicx._midi(name)
            except ValueError:
                continue
            if midi is not None and 24 <= midi <= 99:
                notes.append([start, end, midi, 1.0])
        parts.append(_part(path.stem, PROGRAMS[path.stem], notes))
    return mix, None, {"parts": parts}


def _seed(*keys):
    return int.from_bytes(
        hashlib.sha256("/".join(map(str, keys)).encode()).digest()[:8]
    )


def _seconds(piece):
    """Map score ticks to nominal seconds through the tempo changes."""
    changes = sorted(piece.get("tempos") or [[0, 120]])
    ticks, clock = [0], [0.0]
    qpm = changes[0][1]
    for tick, value in changes:
        clock.append(clock[-1] + (tick - ticks[-1]) * 60 / (qpm * piece["ticks"]))
        ticks.append(tick)
        qpm = value

    def at(tick):
        i = int(np.searchsorted(ticks, tick, side="right")) - 1
        value = changes[0][1] if i == 0 else changes[i - 1][1]
        return clock[i] + (tick - ticks[i]) * 60 / (value * piece["ticks"])

    return at


def _lines(piece):
    """Lines with at least one note starting inside the rendered span."""
    at = _seconds(piece)
    for i, part in enumerate(piece["parts"]):
        number = 0
        for line in part["lines"]:
            if any(at(n[0]) < SECONDS - 1 for n in line):
                number += 1
                yield i, part, number, line


def perform(piece, seed):
    """Humanised performance of every line: (reference, per-line mix settings)."""
    rng = np.random.default_rng(seed)
    at = _seconds(piece)
    depth, period = rng.uniform(0.01, 0.04), rng.uniform(12, 30)
    phase = rng.uniform(0, 2 * np.pi)
    mixing = [(rng.uniform(-6, 6), rng.uniform(-0.7, 0.7)) for _ in piece["parts"]]

    def warp(t):
        # The local tempo stays within +-depth of the score.
        angle = 2 * np.pi * t / period + phase
        return 0.25 + t + depth * period / (2 * np.pi) * (np.cos(phase) - np.cos(angle))

    parts, settings = [], []
    for i, part, number, line in _lines(piece):
        level = rng.uniform(70, 95)
        notes = []
        for onset, duration, midi in sorted(line):
            start = max(0.0, warp(at(onset)) + rng.normal(0, 0.008))
            velocity = int(np.clip(round(level + rng.normal(0, 8)), 30, 120))
            if start < SECONDS:
                end = min(SECONDS, max(start + 0.03, warp(at(onset + duration))))
                notes.append([round(start, 3), round(end, 3), int(midi), velocity])
        notes.sort()
        # A late release must not silence the next attack of the same pitch.
        later = {}
        for note in reversed(notes):
            if note[2] in later:
                note[1] = max(note[0] + 0.001, min(note[1], later[note[2]] - 0.001))
            later[note[2]] = note[0]
        name = part["name"] if number == 1 else f"{part['name']} {number}"
        parts.append((name, part["program"], notes))
        settings.append(mixing[i])
    reference = {
        "parts": [
            _part(name, program, [[a, round(b, 3), p, 1.0] for a, b, p, _ in notes])
            for name, program, notes in parts
        ]
    }
    return reference, [(p, n, *s) for (_, p, n), s in zip(parts, settings, strict=True)]


def _midi_file(lines):
    """One channel per line, with one tick per millisecond."""
    if len(lines) > 15:
        raise ValueError("Cannot render more than 15 lines")
    midi = mido.MidiFile(ticks_per_beat=1000)
    channels = [c for c in range(16) if c != 9]
    for channel, (program, notes, gain, pan) in zip(channels, lines):
        track = mido.MidiTrack()
        midi.tracks.append(track)
        if len(midi.tracks) == 1:
            track.append(mido.MetaMessage("set_tempo", tempo=1_000_000))
        track.append(mido.Message("program_change", channel=channel, program=program))
        # FluidSynth's volume curve is 40 log10(value / 127) dB.
        for control, value in (
            (7, round(90 * 10 ** (gain / 40))),
            (10, round(64 + 63 * pan)),
            (91, 40),
            (93, 0),
        ):
            track.append(
                mido.Message(
                    "control_change",
                    channel=channel,
                    control=control,
                    value=min(127, value),
                )
            )
        events = []
        for start, end, pitch, velocity in notes:
            events.append((round(start * 1000), 1, pitch, velocity))
            events.append((round(end * 1000), 0, pitch, 0))
        clock = 0
        for tick, on, pitch, velocity in sorted(events):
            track.append(
                mido.Message(
                    "note_on" if on else "note_off",
                    channel=channel,
                    note=pitch,
                    velocity=velocity,
                    time=tick - clock,
                )
            )
            clock = tick
    return midi


def _run(*command):
    subprocess.run(
        [str(c) for c in command],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )


def _delay(original, decoded, reach=4000):
    """Samples by which the decoded signal trails the original."""
    a, b = original.sum(1), decoded.sum(1)
    peak = int(np.argmax(np.abs(a)))
    left = max(0, peak - SYNTH_RATE)
    a = a[left : left + 3 * SYNTH_RATE]
    b = np.pad(b, (reach, reach + len(a)))[left : left + len(a) + 2 * reach]
    n = len(a) + len(b)
    corr = np.fft.irfft(np.fft.rfft(b, n) * np.conj(np.fft.rfft(a, n)), n)
    return int(np.argmax(corr[: 2 * reach + 1])) - reach


def _synthesise(midi, soundfont):
    with tempfile.TemporaryDirectory(prefix="rescore-parts-") as tmp:
        mid, wav, mp3, back = (
            Path(tmp) / name for name in ("a.mid", "a.wav", "a.mp3", "b.wav")
        )
        midi.save(mid)
        _run(
            "fluidsynth", "-ni", "-r", SYNTH_RATE, "-g", "0.4", "-C", "0", "-R", "1",
            "-o", "synth.reverb.room-size=0.4", "-o", "synth.reverb.level=0.4",
            "-T", "wav", "-O", "float", "-F", wav, soundfont, mid,
        )  # fmt: skip
        audio, _ = sf.read(wav, dtype="float32", always_2d=True)
        audio = audio[: round(SECONDS * SYNTH_RATE)]
        peak = np.abs(audio).max(initial=0)
        if peak < 1e-6:
            raise ValueError("FluidSynth rendered silence")
        audio = audio * np.float32(0.8 / peak)
        sf.write(wav, audio, SYNTH_RATE, subtype="FLOAT")
        _run("ffmpeg", "-v", "error", "-i", wav, "-b:a", "192k", mp3)
        _run("ffmpeg", "-v", "error", "-i", mp3, "-c:a", "pcm_f32le", back)
        decoded, _ = sf.read(back, dtype="float32", always_2d=True)
    lag = _delay(audio, decoded)
    decoded = decoded[lag:] if lag >= 0 else np.pad(decoded, ((-lag, 0), (0, 0)))
    decoded = decoded[: len(audio)]
    return np.pad(decoded, ((0, len(audio) - len(decoded)), (0, 0)))


def _paths(piece, out_dir):
    name = re.sub(r"[^\w.-]", "_", str(piece["id"]))[:150]
    return Path(out_dir) / (name + ".flac"), Path(out_dir) / (name + ".json")


def render(piece, out_dir, seed, soundfont=SOUNDFONT):
    """Write a stereo mix and its reference; return both paths."""
    audio_path, ref_path = _paths(piece, out_dir)
    audio_path.parent.mkdir(parents=True, exist_ok=True)
    reference, lines = perform(piece, seed)
    audio = _synthesise(_midi_file(lines), soundfont)
    sf.write(audio_path, np.clip(audio, -1, 1), SYNTH_RATE)
    # The reference is written last and marks the pair as complete.
    tmp = ref_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(reference))
    tmp.replace(ref_path)
    return audio_path, ref_path


def load(audio_path, ref_path):
    """(mono, stereo [samples, 2], reference) at 22050 Hz, like phenicx()."""
    audio, rate = sf.read(audio_path, dtype="float32", always_2d=True)
    stereo = soxr.resample(audio, rate, RATE)
    return stereo.mean(axis=1), stereo, json.loads(Path(ref_path).read_text())


def _pieces(split, root):
    files = sorted(Path(root).glob(f"{split}-*.jsonl.gz"))
    if not files:
        raise FileNotFoundError(f"No {split}-*.jsonl.gz under {root}")
    for path in files:
        with gzip.open(path, "rt", encoding="utf-8") as stream:
            for number, line in enumerate(stream):
                yield (path, number), json.loads(line)


def select(split, n, root=None):
    """Deterministic pieces, one per group, spread evenly over the line counts."""
    root = root or CACHE / "pdmx/events"
    eligible = []
    for where, piece in _pieces(split, root):
        count = sum(1 for _ in _lines(piece))
        if 3 <= count <= 10:
            eligible.append(
                (
                    _seed(split, piece["id"]),
                    str(piece.get("group", piece["id"])),
                    next(i for i, (_, high) in enumerate(STRATA) if count <= high),
                    where,
                )
            )
    eligible.sort()
    queues = [[e for e in eligible if e[2] == i] for i in range(len(STRATA))]
    used, chosen = set(), []
    # Take turns between strata; a short stratum leaves its share to the others.
    while len(chosen) < n and any(queues):
        for queue in queues:
            while queue and queue[0][1] in used:
                queue.pop(0)
            if queue and len(chosen) < n:
                used.add(queue[0][1])
                chosen.append(queue.pop(0)[3])
    wanted = set(chosen)
    found = {w: p for w, p in _pieces(split, root) if w in wanted}
    return [found[w] for w in chosen]


def rendered_set(split, n, root=None, cache=None):
    """Render (or reuse) n pieces; return (audio path, reference path) pairs."""
    out = Path(cache or CACHE / "parts") / split
    result = []
    for piece in select(split, n, root):
        paths = _paths(piece, out)
        if not all(p.is_file() for p in paths):
            paths = render(piece, out, _seed("render", split, piece["id"]))
        result.append(paths)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split")
    parser.add_argument("--count", type=int, default=30)
    args = parser.parse_args()
    for audio, _ in rendered_set(args.split, args.count):
        print(audio, flush=True)


if __name__ == "__main__":
    main()
