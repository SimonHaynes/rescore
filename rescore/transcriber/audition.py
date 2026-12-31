"""Agent inspection of melody decisions and stereo playback against the input."""

import numpy as np
import soundfile as sf

from .audio import RATE, decode
from ..score.sheet import DIV


def selection(sheet, bars):
    start, end = bars or (1, len(sheet["bars"]))
    if not 1 <= start <= end <= len(sheet["bars"]):
        raise ValueError("Expected an inclusive range of bar numbers in the sheet")
    return range(start - 1, end)


def inspect_bars(sheet, bars=None, *, flagged=False):
    """Include held notes and return compact evidence for comparing phrases."""
    selected = selection(sheet, bars)
    decisions = sheet.get("detection", {}).get("decisions", [])
    width = sheet["meter"] * DIV
    report = []
    held = {}
    for i, bar in enumerate(sheet["bars"]):
        entry = {
            "bar": i + 1,
            "seconds": bar["time"],
            "chords": bar["chords"],
            "melody": bar["melody"],
        }
        flags = list(decisions[i]["flags"]) if decisions else []
        if "repeat" in bar:
            entry["repeat"] = bar["repeat"]
        for voice in ("melody", "response", "bass"):
            if voice not in bar:
                continue
            entry[voice] = bar[voice]
            end, last = held.get(voice, (-width, None))
            if end > i * width:
                label = "held" if voice == "melody" else voice + "_held"
                entry[label] = [min(width, end - i * width), last]
            for t, d, p in bar[voice]:
                if last and i * width + t - end <= DIV and abs(p - last) > 12:
                    flags.append(
                        "leap over an octave"
                        if voice == "melody"
                        else voice + " leap over an octave"
                    )
                end, last = t + d + i * width, p
            held[voice] = (end, last)
        if i in selected and (flags or not flagged):
            if "detected_parts" in sheet:
                start, end = (sheet["beats"][j * sheet["meter"]] for j in (i, i + 1))
                entry["detected_parts"] = {
                    name: [note for note in notes if note[0] < end and note[1] > start]
                    for name, notes in sheet["detected_parts"].items()
                }
            if decisions:
                entry.update(decisions[i])
            entry["flags"] = list(dict.fromkeys(flags))
            report.append(entry)
    return report


def audition(sheet, audio_path, output, bars=None, voice="melody"):
    """Render a clean guide at source tempo, before any arranging or octave edits."""
    if output.suffix.lower() not in (".wav", ".mp3"):
        raise ValueError("Use a .wav or .mp3 output for audition")
    selected = selection(sheet, bars)
    part_voices = {"pitches", "attacks", "strings", "woodwinds", "brass", "contour"}
    if voice in part_voices:
        detected = sheet.get("detected_parts", {})
        if voice not in detected:
            raise ValueError(f"Sheet has no {voice} part")
    elif voice != "all" and voice not in sheet["bars"][0]:
        raise ValueError(f"Sheet has no {voice} part")
    audio = decode(audio_path)
    meter = sheet["meter"]
    # Sheets from the first release only recorded barlines.
    if "beats" in sheet:
        seconds = sheet["beats"]
        ticks = np.arange(len(seconds)) * DIV
    else:
        seconds = [bar["time"] for bar in sheet["bars"]]
        seconds.append(seconds[-1] + meter * 60 / sheet["bpm"])
        ticks = np.arange(len(seconds)) * DIV * meter

    def sample(t):
        return round(RATE * np.interp(t, ticks, seconds))

    first = max(0, sample(selected.start * meter * DIV))
    last = min(len(audio), sample(selected.stop * meter * DIV))
    if first >= last:
        raise ValueError("No audio in the selected bars")
    audio = audio[first:last]
    guide = np.zeros(len(audio), np.float32)

    def play(start, end, pitch, gain):
        a = max(0, start - first)
        b = min(len(audio), end - first)
        if b <= a:
            return
        time = np.arange(b - a) / RATE
        phase = 2 * np.pi * 440 * 2 ** ((pitch - 69) / 12) * time
        env = np.minimum(1, time / 0.009) * np.minimum(
            1, ((b - a) / RATE - time) / 0.025
        )
        guide[a:b] += gain * env * (np.sin(phase) + 0.15 * np.sin(phase * 2))

    if voice in part_voices:
        for at, end, pitch, _ in sheet["detected_parts"][voice]:
            play(round(at * RATE), round(end * RATE), pitch, 1)
    else:
        for i, bar in enumerate(sheet["bars"][: selected.stop]):
            for part, gain in (("melody", 0.58), ("response", 0.32), ("bass", 0.48)):
                if voice not in ("all", part):
                    continue
                for at, d, pitch in bar.get(part, []):
                    t = i * meter * DIV + at
                    play(sample(t), sample(t + d), pitch, gain if voice == "all" else 1)
    peak = np.max(np.abs(guide)) if len(guide) else 0
    if peak > 1:
        guide /= peak
    scale = np.clip(np.sqrt(np.mean(audio**2)) * 1.4, 0.04, 0.45)
    sf.write(output, np.column_stack([audio, guide * scale]), RATE)
    return {
        "output": str(output),
        "seconds": round(len(audio) / RATE, 3),
        "left": "recording",
        "right": "detected " + voice if voice != "all" else "all detected voices",
    }
