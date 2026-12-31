"""MusicXML 4.0 score-partwise export from absolute concert-pitch ticks."""

import xml.etree.ElementTree as ET
from pathlib import Path

from .instruments import ENSEMBLES, PARTS
from .review import attacks, review
from ..score.notation import _spell, tag
from ..score.sheet import DIV

TYPES = {
    16: "whole",
    12: "half",
    8: "half",
    6: "quarter",
    4: "quarter",
    3: "eighth",
    2: "eighth",
    1: "16th",
}


def _signature(attrs, score, player):
    fifths = score["fifths"] + {0: 0, 2: 2, 7: 1, 12: 0}[player.shift]
    if fifths > 6:
        fifths -= 12
    key = tag(attrs, "key")
    tag(key, "fifths", fifths)
    tag(key, "mode", score["mode"])
    return fifths


def _attributes(measure, score, player, piano):
    attrs = tag(measure, "attributes")
    tag(attrs, "divisions", DIV)
    fifths = _signature(attrs, score, player)
    time = tag(attrs, "time")
    tag(time, "beats", score["meter"])
    tag(time, "beat-type", 4)
    if piano:
        tag(attrs, "staves", 2)
    for i, sign in enumerate(["G", "F"] if piano else [player.clef], 1):
        clef = tag(attrs, "clef", number=str(i))
        tag(clef, "sign", sign)
        tag(clef, "line", {"G": 2, "F": 4, "C": 3}[sign])
    if player.shift:
        trans = tag(attrs, "transpose")
        tag(trans, "diatonic", {2: -1, 7: -4, 12: 0}[player.shift])
        tag(trans, "chromatic", -(player.shift % 12))
        if player.shift == 12:
            tag(trans, "octave-change", -1)
    return fifths


def _split(t, d):
    # Start offbeat values on the beat again before extending over another beat.
    while d:
        n = next(
            n
            for n in TYPES
            if n <= d
            and (
                (t % 4 == 0 and (n < 8 or t % 8 == 0 or n == 8))
                or t % 4 + n <= 4
                and (t % 2 == 0 or n == 1)
            )
        )
        yield t, n
        t += n
        d -= n


def _measures(part, count, length):
    bars = [[] for _ in range(count)]
    for t, group in attacks(part):
        end = t + group[0][1]
        chord = [p for _, _, p in group]
        for i in range(t // length, (end - 1) // length + 1):
            a, b = max(t, i * length), min(end, (i + 1) * length)
            for local, d in _split(a % length, b - a):
                here = local + i * length
                bars[i].append((local, d, chord, here > t, here + d < end))
    for bar in bars:
        cursor = 0
        events = []
        for event in bar:
            events.extend(
                (t, d, [], False, False) for t, d in _split(cursor, event[0] - cursor)
            )
            events.append(event)
            cursor = event[0] + event[1]
        if bar:
            events.extend(
                (t, d, [], False, False) for t, d in _split(cursor, length - cursor)
            )
        else:
            events.append((0, length, [], False, False))
        yield events


def _staff(measure, events, player, fifths, staff, detached, offset):
    for j, (t, d, chord, stop, start) in enumerate(events):
        for i, pitch in enumerate(chord or [None]):
            note = tag(measure, "note")
            if i:
                tag(note, "chord")
            if pitch is None:
                tag(note, "rest", **({"measure": "yes"} if len(events) == 1 else {}))
            else:
                p = tag(note, "pitch")
                step, alter, octave = _spell(pitch + player.shift, fifths)
                tag(p, "step", step)
                if alter:
                    tag(p, "alter", alter)
                tag(p, "octave", octave)
            tag(note, "duration", d)
            ties = (["stop"] if stop else []) + (["start"] if start else [])
            for tie in ties:
                tag(note, "tie", type=tie)
            tag(note, "voice", staff or 1)
            if chord or len(events) > 1:
                tag(note, "type", TYPES[d])
                if d in (3, 6, 12):
                    tag(note, "dot")
            if staff:
                tag(note, "staff", staff)
            if not i and chord and d < 4:
                for beam, limit in enumerate((3, 1), 1):
                    if d > limit:
                        break

                    def adjacent(k, t=t, limit=limit):
                        return (
                            0 <= k < len(events)
                            and events[k][2]
                            and events[k][1] <= limit
                            and events[k][0] // 4 == t // 4
                        )

                    left, right = adjacent(j - 1), adjacent(j + 1)
                    if left or right:
                        tag(
                            note,
                            "beam",
                            "continue"
                            if left and right
                            else "end"
                            if left
                            else "begin",
                            number=str(beam),
                        )
                    elif beam == 2 and note.find("beam") is not None:
                        tag(
                            note,
                            "beam",
                            "forward hook" if t % 2 == 0 else "backward hook",
                            number="2",
                        )
            short = not i and chord and not ties and t + offset in detached
            if ties or short:
                markings = tag(note, "notations")
                for tie in ties:
                    tag(markings, "tied", type=tie)
                if short:
                    tag(tag(markings, "articulations"), "staccato")


def _declaration(listing, index, player):
    pid = f"P{index}"
    part = tag(listing, "score-part", id=pid)
    tag(part, "part-name", player.name)
    tag(part, "part-abbreviation", player.short)
    instrument = tag(part, "score-instrument", id=pid + "-I1")
    tag(instrument, "instrument-name", player.name)
    midi = tag(part, "midi-instrument", id=pid + "-I1")
    tag(midi, "midi-channel", index + int(index >= 10))
    tag(midi, "midi-program", player.program)


def export(score, path):
    problems = review(score)["errors"]
    if problems:
        raise ValueError(", ".join(problems[:4]))
    root = ET.Element("score-partwise", version="4.0")
    title = score["title"] + " — " + score["ensemble"].replace("-", " ").title()
    tag(tag(root, "work"), "work-title", title)
    tag(root, "movement-title", title)
    tag(tag(tag(root, "identification"), "encoding"), "software", "Rescore")
    listing = tag(root, "part-list")
    piano = score["ensemble"] == "piano"
    ids = ["rh"] if piano else ENSEMBLES[score["ensemble"]]
    length = DIV * score["meter"]
    detached = {k: set(p.get("detached", [])) for k, p in score["parts"].items()}
    changes = {c["bar"]: c for c in score.get("changes", [])}
    for index, key in enumerate(ids, 1):
        player = PARTS[key]
        if score["ensemble"] == "orchestra" and index in (1, 5, 8):
            group = tag(listing, "part-group", type="start", number="1")
            tag(group, "group-symbol", "bracket")
            tag(group, "group-barline", "yes")
        _declaration(listing, index, player)
        if score["ensemble"] == "orchestra" and index in (4, 7, 12):
            tag(listing, "part-group", type="stop", number="1")
        part = tag(root, "part", id=f"P{index}")
        upper = _measures(score["parts"][key], score["bars"], length)
        marks = dict(score["parts"][key]["marks"])
        if piano:
            lower = _measures(score["parts"]["lh"], score["bars"], length)
            lower_marks = dict(score["parts"]["lh"]["marks"])
        for i, events in enumerate(upper):
            bar = tag(part, "measure", number=str(i + 1))
            if not i:
                fifths = _attributes(bar, score, player, piano)
                if index == 1:
                    direction = tag(bar, "direction", placement="above")
                    metro = tag(tag(direction, "direction-type"), "metronome")
                    tag(metro, "beat-unit", "quarter")
                    tag(metro, "per-minute", score["bpm"])
                    tag(direction, "sound", tempo=str(score["bpm"]))
            elif i + 1 in changes:
                fifths = _signature(tag(bar, "attributes"), changes[i + 1], player)
            if index == 1 and score.get("beat_durations"):
                for beat in range(score["meter"]):
                    duration = score["beat_durations"][i * score["meter"] + beat]
                    # Playback-only timing, with one printed metronome mark.
                    sound = tag(bar, "sound", tempo=str(round(60 / duration, 3)))
                    if beat:
                        tag(sound, "offset", beat * DIV)
            if index == 1 and i and i % 8 == 0:
                tag(
                    tag(tag(bar, "direction", placement="above"), "direction-type"),
                    "rehearsal",
                    i // 8,
                )
            for staff, dynamics in enumerate(
                (marks, lower_marks) if piano else (marks,), 1
            ):
                if i * length in dynamics:
                    direction = tag(bar, "direction", placement="below")
                    tag(
                        tag(tag(direction, "direction-type"), "dynamics"),
                        dynamics[i * length],
                    )
                    if piano:
                        tag(direction, "staff", staff)
            _staff(
                bar,
                events,
                player,
                fifths,
                1 if piano else None,
                detached[key],
                i * length,
            )
            if piano:
                tag(tag(bar, "backup"), "duration", length)
                _staff(
                    bar, next(lower), PARTS["lh"], fifths, 2, detached["lh"], i * length
                )
            if i == score["bars"] - 1:
                tag(tag(bar, "barline", location="right"), "bar-style", "light-heavy")
    ET.indent(root)
    Path(path).write_bytes(ET.tostring(root, encoding="utf-8", xml_declaration=True))
