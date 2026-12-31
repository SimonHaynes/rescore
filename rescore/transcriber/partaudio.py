"""Hear a full-parts score beside its recording: recording left, score right."""

import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf

from .audio import RATE, decode

SOUNDFONT = Path("/usr/share/sounds/sf2/FluidR3_GM.sf2")
DYNAMICS = {"ppp": 32, "pp": 44, "p": 55, "mp": 67, "mf": 80, "f": 94,
            "ff": 106, "fff": 118, "sfz": 110}


def clock_edges(score):
    """Use the performance where available, otherwise follow the printed tempi."""
    if score.get("beat_durations"):
        return score.get("origin", 0) + np.cumsum([0, *score["beat_durations"]])
    from ..score.partscore import DIV

    bars, beats = score["bars"], score["beats"]
    unit = 4 / score.get("beat_type", 4)
    tempos = np.full(bars, score["bpm"], float)
    for bar, bpm in sorted(score.get("tempo_marks", [])):
        if not 0 <= bar < bars or not np.isfinite(bpm) or bpm <= 0:
            raise ValueError("Invalid tempo change for audition")
        tempos[bar:] = bpm
    if not np.all(np.isfinite(tempos) & (tempos > 0)):
        raise ValueError("The audition needs a positive tempo")
    origin = 0.
    if score.get("pickup_ticks"):
        pickup = score["pickup_ticks"] / score.get("divisions", DIV)
        origin = (pickup - unit * beats) * 60 / tempos[0]
    return score.get("origin", origin) + np.r_[0., np.cumsum(np.repeat(60 * unit / tempos, beats))]


def velocities(score, part):
    """Realise editorial dynamics without changing the printed durations."""
    from ..score.partscore import DIV

    bar_ticks = score.get("divisions", DIV) * score.get("beats", 4) * 4 // score.get("beat_type", 4)
    base = 0 if score.get("pickup_ticks") else 1
    at = np.asarray([t for line in part["lines"] for t, d, p in line])
    result = np.full(len(at), 84., float)
    marks = []
    for bar, name, *offset in part.get("dynamics", []):
        t = (bar - base) * bar_ticks + (offset[0] if offset else 0)
        marks.append((t, DYNAMICS.get(name, 84)))
    for t, value in sorted(marks):
        result[at >= t] = value
    for bar, end, kind, *offsets in part.get("hairpins", []):
        a, b = offsets or (0, 0)
        start = (bar-base) * bar_ticks + a
        stop = (end-base) * bar_ticks + b
        if stop <= start:
            raise ValueError("Hairpin must end after it starts")
        mask = (at >= start) & (at < stop)
        if mask.any():
            initial = next((v for t, v in sorted(marks, reverse=True) if t <= start), 84)
            delta = 16 if kind == "crescendo" else -16
            target = next((v for t, v in marks if t == stop), initial + delta)
            result[mask] = initial + (target-initial) * (at[mask]-start) / (stop-start)
    for bar in part.get("accents", []):
        result[at == (bar-base)*bar_ticks] += 9
    return np.rint(result).clip(1, 127).astype(int).tolist()


def bar_interval(score, bars):
    """Return the time span of the requested printed bars, including bar zero."""
    first, last = bars
    edges = clock_edges(score)
    beats = score["beats"]
    base = 0 if score.get("pickup_ticks") else 1
    if not base <= first <= last < base + score["bars"]:
        raise ValueError(f"Select printed bars {base} to {base + score['bars'] - 1}")
    low = edges[(first-base) * beats]
    if first == base == 0:
        pickup_beats = score["pickup_ticks"] * score.get("beat_type", 4) / (4 * score["divisions"])
        low = np.interp(beats - pickup_beats, np.arange(len(edges)), edges)
    return float(low), float(edges[(last-base+1)*beats])


def tracks(score):
    """(program, [(start, end, pitch)]) per part, in recording time."""
    from ..score.partscore import DIV

    edges = clock_edges(score)
    ticks = np.arange(len(edges)) * score.get("divisions", DIV) * 4 / score.get("beat_type", 4)

    def clock(t):
        return float(np.interp(t, ticks, edges))

    return [
        (p["program"], [(clock(t), clock(t + d), n)
                        for line in p["lines"] for t, d, n in line])
        for p in score["parts"]
    ]  # fmt: skip


def audition_parts(score, audio_path, output, bars=None):
    from .recognition import audio_id

    if score.get("source_sha256") and score["source_sha256"] != audio_id(audio_path):
        raise ValueError("Recording does not match this score")
    try:
        import pretty_midi
    except ImportError as exc:
        raise ValueError("Install the audition extra to hear parts") from exc

    if not shutil.which("fluidsynth") or not SOUNDFONT.is_file():
        raise ValueError("Install fluidsynth and the FluidR3 GM soundfont to hear parts")
    audio = decode(audio_path)
    midi = pretty_midi.PrettyMIDI()
    for part, (program, notes) in zip(score["parts"], tracks(score), strict=True):
        percussion = part.get("unpitched")
        player = pretty_midi.Instrument(program, is_drum=percussion is not None,
                                       name=part.get("name", ""))
        player.notes = [
            pretty_midi.Note(level, percussion - 1 if percussion is not None else n,
                             max(a, 0), max(b - 0.01, a + 0.03, 0.03))
            for (a, b, n), level in zip(notes, velocities(score, part), strict=True)
            if b > 0
        ]
        midi.instruments.append(player)
    with tempfile.TemporaryDirectory(prefix="rescore-listen-") as tmp:
        mid, wav = Path(tmp) / "a.mid", Path(tmp) / "a.wav"
        midi.write(str(mid))
        subprocess.run(
            ["fluidsynth", "-ni", "-r", str(RATE), "-g", "0.4", "-T", "wav",
             "-F", str(wav), str(SOUNDFONT), str(mid)],
            check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )  # fmt: skip
        guide = sf.read(wav, dtype="float32", always_2d=True)[0].mean(1)
    guide = np.pad(guide, (0, max(0, len(audio) - len(guide))))[: len(audio)]
    first, last = 0, len(audio)
    if bars:
        a, b = bar_interval(score, bars)
        first = max(0, round(a * RATE))
        last = min(last, round(b * RATE))
        if first >= last:
            raise ValueError("No audio in the selected bars")
    audio, guide = audio[first:last], guide[first:last]
    loud = np.sqrt(np.mean(audio**2)) / max(np.sqrt(np.mean(guide**2)), 1e-6)
    stereo = np.column_stack([audio, guide * loud])
    stereo *= min(1, 0.97 / max(np.abs(stereo).max(), 1e-6))
    sf.write(output, stereo, RATE)
    return {"output": str(output), "left": "recording", "right": "score",
            "clock": "performance" if score.get("beat_durations") else "printed",
            "seconds": round(len(audio) / RATE, 1)}  # fmt: skip
