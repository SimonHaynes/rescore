"""Turn a recording into a score with one staff for every part that can be heard."""

import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from . import labelled, lines
from ..score import partscore

DIV = 12
LOW, HIGH = 24, 99
# Instruments that play several notes at once stay together on their own staves.
CHORDAL = {
    "acoustic_piano", "electric_piano", "chromatic_percussion", "organ",
    "acoustic_guitar", "clean_electric_guitar", "distorted_electric_guitar",
    "orchestral_harp", "synth_pad",
}  # fmt: skip
# One player, one note at a time. Overlaps here are ringing notes or overtones.
SOLO = {"electric_bass", "acoustic_bass", "contrabass", "tuba", "timpani"}
CLEAR = 0.25  # The detector score its published results use
LIKELY = 0.35  # Below this, writing a note does more harm than good
ORCHESTRA = 6  # From this many instruments, each is treated as a section
# Sounding ranges, used only to place notes that arrive without a label.
RANGES = {
    "violin": (55, 100), "viola": (48, 88), "cello": (36, 81), "contrabass": (28, 62),
    "acoustic_bass": (28, 62), "electric_bass": (28, 65), "flutes": (60, 98),
    "oboe": (58, 91), "english_horn": (52, 81), "clarinet": (50, 91),
    "bassoon": (34, 75), "french_horn": (34, 77), "trumpet": (52, 86),
    "trombone": (34, 74), "tuba": (26, 60), "timpani": (38, 57), "voice": (40, 84),
}  # fmt: skip


def pooled(audio, eager=False):
    """Unlabelled notes from the frozen Dettato model.

    `eager` lowers its thresholds to offer weak candidates for judging.
    """
    from . import pretrained

    maps = pretrained.cached_maps(audio)
    # The cache drops pitches outside 24-99. Restore the layout notes() expects.
    full = np.zeros((len(maps), 88, 6), np.float32)
    full[:, 3:79] = maps
    net = pretrained.load()
    if eager:
        net.th = {**net.th, "on_th": 0.08, "v2_th": 0.12, "fr_th": 0.25}
    found = net.notes({k: full[:, :, i] for i, k in enumerate(pretrained.HEADS)})
    fields = (found[k] for k in ("onset", "offset", "pitch", "conf"))
    return [
        {"start": float(a), "end": float(b), "pitch": int(p), "heard": float(c)}
        for a, b, p, c in zip(*fields, strict=True)
        if LOW <= p <= HIGH
    ]


def fuse(plain, named, tolerance=0.06):
    """Pair each labelled note with the nearest plain start at the same pitch.

    Notes found by one listener only are kept, with the missing score at zero.
    """
    by_pitch = defaultdict(list)
    for i, n in enumerate(plain):
        by_pitch[n["pitch"]].append(i)
    pairs = []
    for j, n in enumerate(named):
        for i in by_pitch[n["pitch"]]:
            gap = abs(plain[i]["start"] - n["start"])
            if gap <= tolerance:
                pairs.append((gap, i, j))
    match, used = {}, set()
    for _, i, j in sorted(pairs):
        if j not in match and i not in used:
            match[j] = i
            used.add(i)
    out = []
    for j, n in enumerate(named):
        if n["instrument"] == "drums" or not LOW <= n["pitch"] <= HIGH:
            continue
        note = {
            "start": n["start"], "end": n["end"], "pitch": n["pitch"],
            "instrument": n["instrument"], "program": n["program"],
            "named": labelled.confidence(n), "label": n["p_instrument"], "heard": 0.0,
        }  # fmt: skip
        if j in match:
            # Dettato times starts more finely than MuScriptor's 10 ms tokens.
            other = plain[match[j]]
            note.update(start=other["start"], heard=other["heard"])
            note["end"] = max(note["end"], note["start"] + 0.05)
        out.append(note)
    out += [
        {**n, "instrument": None, "program": None, "named": 0.0, "label": 0.0}
        for i, n in enumerate(plain)
        if i not in used
    ]
    return sorted(out, key=lambda n: (n["start"], n["pitch"]))


def believe(note, labels=True):
    """Odds that a note is real, as measured on 11,000 notes of real orchestras.

    A note both listeners report is right far more often than its score suggests.
    """
    if not labels:
        return note["heard"]
    if note["heard"] < CLEAR:
        return 0.0  # Label-only notes were mostly mistimed or wrong
    if note["named"] > 0:
        return min(0.35 + 0.72 * note["heard"], 0.98)
    return min(1.07 * note["heard"] - 0.03, 0.95)


def adopt(notes):
    """Give unlabelled notes to the instrument whose nearby playing fits them best."""
    known = defaultdict(list)
    for n in notes:
        if n["instrument"]:
            known[n["instrument"]].append((n["start"], n["end"], n["pitch"]))
    tables = {k: np.array(v) for k, v in known.items()}
    program = {n["instrument"]: n["program"] for n in notes if n["instrument"]}
    for n in notes:
        if n["instrument"] or not tables:
            continue
        best = {}
        for name, t in tables.items():
            low, high = RANGES.get(name, (LOW, HIGH))
            outside = max(low - n["pitch"], n["pitch"] - high, 0)
            near = np.exp(-np.abs(t[:, 0] - n["start"]) / 3)
            distance = np.abs(t[:, 2] - n["pitch"])
            fit = (near * np.exp(-distance / 5)).sum() / (near.sum() + 0.5)
            clash = (t[:, 0] < n["start"]) & (t[:, 1] > n["start"] + 0.08)
            busy = clash.any() and name not in CHORDAL
            best[name] = np.log(fit + 1e-6) - 0.8 * outside - 0.7 * busy
        n["instrument"] = max(best, key=best.get)
        n["program"], n["placed"] = program[n["instrument"]], True


def players(name, spans):
    """How many lines share an instrument, judging by how often notes overlap."""
    if name in SOLO:
        return 1
    most = 4 if name in CHORDAL else 6 if name is None else 3
    return lines.how_many(spans, limit=most)


def prune(notes, share=0.03):
    """Rehome notes whose instrument sounds too rarely to deserve a staff."""
    total = defaultdict(float)
    for n in notes:
        total[n["instrument"]] += min(n["end"] - n["start"], 2.0)
    floor = share * sum(total.values())
    weak = {k for k, v in total.items() if k and v < floor}
    if len(weak) < sum(k is not None for k in total):
        for n in notes:
            if n["instrument"] in weak:
                n["instrument"] = n["program"] = None
        adopt(notes)


def arrange_parts(notes, wanted=None):
    """Group by instrument, then separate the players who share one.

    In an orchestra each section keeps one staff. Guessing at extra players there
    scored worse than leaving them together as voices.
    """
    groups = defaultdict(list)
    for n in notes:
        groups[n["instrument"]].append(n)
    counts = {}
    for name, group in groups.items():
        spans = [(n["start"], n["end"], n["pitch"]) for n in group]
        counts[name] = players(name, spans)
    whole = {k for k in groups if k in CHORDAL}
    if not wanted and len([k for k in groups if k]) >= ORCHESTRA:
        whole = set(groups)
        counts = {k: v if k in CHORDAL else min(v, 2) for k, v in counts.items()}
    if wanted:
        fixed = [k for k in groups if k in whole]
        free = [k for k in groups if k not in whole]
        # Add or remove players where that changes crowding the most.
        while free and sum(counts[k] for k in free) + len(fixed) != wanted:
            total = sum(counts[k] for k in free) + len(fixed)
            crowd = {
                k: (
                    lines.polyphony([(n["start"], n["end"]) for n in groups[k]])
                    > counts[k] - (total > wanted)
                ).mean()
                for k in free
            }
            if total < wanted:
                counts[max(crowd, key=crowd.get)] += 1
            else:
                shared = [k for k in free if counts[k] > 1]
                if not shared:
                    break
                counts[min(shared, key=crowd.get)] -= 1
    parts = []
    for name, group in groups.items():
        spans = [(n["start"], n["end"], n["pitch"]) for n in group]
        owner = lines.split(spans, counts[name])
        split = [
            [n for n, o in zip(group, owner, strict=True) if o == j]
            for j in range(counts[name])
        ]
        split = [s for s in split if s]
        title = (name or "part").replace("_", " ").title()
        # Unnamed parts borrow a one-staff string sound for playback.
        program = 48 if name is None else group[0]["program"]
        if name in whole:
            parts.append({"name": title, "program": program, "lines": split})
        else:
            parts.extend(
                {"name": title, "program": program, "lines": [s]} for s in split
            )
    return parts


def snap(notes, beats):
    """Place starts on sixteenths or triplets, choosing once per beat for everyone."""
    beats = np.asarray(beats)
    index = np.arange(len(beats))

    def clock(t):
        return np.interp(t, beats, index)

    where = np.array([clock(n["start"]) for n in notes])
    weight = np.array([0.2 + n["odds"] for n in notes])
    beat = np.clip(np.floor(where + 0.1).astype(int), 0, len(beats) - 2)
    triple = np.zeros(len(beats), bool)
    for b in np.unique(beat):
        inside = beat == b
        place, w = where[inside] - b, weight[inside]
        error = [
            (w * np.abs(place[:, None] - np.arange(d + 1) / d).min(1)).sum()
            for d in (4, 3)
        ]
        off = (np.abs(place - 1 / 3) < 0.09) | (np.abs(place - 2 / 3) < 0.09)
        triple[b] = off.sum() >= 2 and error[1] < 0.6 * error[0]
    for n, b, t in zip(notes, beat, where, strict=True):
        unit = 4 if triple[b] else 3
        n["tick"] = int(b * DIV + round((t - b) * DIV / unit) * unit)
        n["stop"] = float(clock(n["end"]) * DIV)
        n["unit"] = unit
    return triple


def notate(line, end):
    """Tick lists without overlaps. Small gaps at note ends are closed."""
    chords = defaultdict(dict)
    for n in line:
        old = chords[n["tick"]].get(n["pitch"])
        if old is None or n["odds"] > old["odds"]:
            chords[n["tick"]][n["pitch"]] = n
    ticks = sorted(t for t in chords if t < end)
    out = []
    for t, after in zip(ticks, [*ticks[1:], end], strict=True):
        group = chords[t]
        unit = next(iter(group.values()))["unit"]
        length = np.median([n["stop"] for n in group.values()]) - t
        length = max(unit, round(length / unit) * unit)
        room = after - t
        # A short silence before the next note is articulation, so it is not written.
        if length >= room or room - length <= max(unit, 0.3 * room):
            length = room if room <= 4 * DIV or length > 0.8 * room else length
        out.extend(
            ([t, int(min(length, room)), p], n["odds"]) for p, n in sorted(group.items())
        )
    return out


def assemble(sheet, parts, doubt=0.6):
    count = len(sheet["bars"])
    end = count * sheet["meter"] * DIV
    result = []
    for k, part in enumerate(parts):
        written, unsure = [], []
        for line in part["lines"]:
            notes = notate(line, end)
            if notes:
                unsure += [
                    [len(written), i] for i, (_, odds) in enumerate(notes) if odds < doubt
                ]
                written.append([n for n, _ in notes])
        if written:
            result.append(
                {"id": f"p{k + 1}", "name": part["name"], "program": part["program"],
                 "lines": written, "uncertain": unsure}
            )  # fmt: skip
    result.sort(key=lambda p: order(p))
    beats = np.diff(sheet["beats"]).round(4).tolist()
    return {
        "title": sheet["title"], "bars": count, "beats": sheet["meter"], "beat_type": 4,
        "bpm": sheet["bpm"], "fifths": sheet["fifths"], "mode": sheet["mode"],
        "changes": sheet["changes"], "beat_durations": beats,
        "origin": round(float(sheet["beats"][0]), 4), "parts": result,
    }  # fmt: skip


def order(part):
    """Conventional score order: winds, brass, percussion, voices, keys, strings."""
    p = part["program"]
    place = (
        0 if 64 <= p <= 79 else 1 if 56 <= p <= 63 else 2 if p in (47, *range(8, 16))
        else 3 if 52 <= p <= 54 else 6 if 40 <= p <= 51 else 5 if p < 24 else 4
    )  # fmt: skip
    pitches = [n[2] for line in part["lines"] for n in line]
    return place, -float(np.median(pitches))


def extract(path, output, *, parts=None, model="medium", labels=True, instruments=None,
            context=False, **timing):
    """Chords and expectation are optional: they found no extra notes on real music."""
    from .audio import decode
    from .lead_sheet import analyze

    from . import judge

    path, output = Path(path), Path(output)
    sheet = analyze(path, **timing)
    trained = context and labels and judge.ready()
    if context and not trained:
        raise ValueError("Context needs labels, data/judge.npz and the music models")
    plain = pooled(decode(path), eager=True)
    named = []
    if labels:
        named = labelled.listen(path, model, instruments)
        if not instruments:
            instruments = labelled.present(named)
            named = labelled.listen(path, model, instruments) if instruments else named
    notes = fuse(plain, named)
    for n in notes:
        n["odds"] = believe(n, labels)
    adopt(notes)
    if trained:
        # Rhythm is needed before expectation can be judged, and again afterwards.
        snap(notes, sheet["beats"])
        odds, level = judge.decide(
            judge.Judge.load(), notes, sheet["beats"], sheet["meter"], players,
            judge.load_models(),
        )  # fmt: skip
        for n, p in zip(notes, odds, strict=True):
            n["odds"] = float(p)
        notes = [n for n in notes if n["odds"] >= level]
    else:
        level = LIKELY if labels else CLEAR
        notes = [n for n in notes if n["odds"] >= level]
    if not notes:
        raise ValueError("No pitched notes found")
    prune(notes)
    snap(notes, sheet["beats"])
    score = assemble(sheet, arrange_parts(notes, parts))
    report = partscore.export(score, output)
    draft = output.with_suffix(".json")
    draft.write_text(json.dumps(score, indent=1))
    return {
        "output": str(output), "score": str(draft), **report,
        "instruments": instruments or [], "labelled": labels, "judged": trained,
        "uncertain": sum(len(p["uncertain"]) for p in score["parts"]),
        "names": [p["name"] for p in score["parts"]],
    }  # fmt: skip
