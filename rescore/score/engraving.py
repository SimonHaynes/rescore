"""Optional performance markings for an edited, part-by-part MusicXML score.

All bar numbers match the printed bar numbers. An opening anacrusis is bar 0.
The input note data remain in concert pitch. Markings never change that data.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET

from .notation import tag


def _direction(measure, kind, value, *, above=True, offset=0, staff=None, system=False):
    direction = ET.Element("direction", placement="above" if above else "below")
    if system:
        direction.set("system", "only-top")
    content = tag(direction, "direction-type")
    if kind == "dynamic":
        if value not in {"ppp", "pp", "p", "mp", "mf", "f", "ff", "fff", "fp", "sfz"}:
            raise ValueError(f"Unsupported dynamic {value!r}")
        tag(tag(content, "dynamics"), value)
    elif kind == "wedge":
        tag(content, "wedge", type=value)
    elif kind == "rehearsal":
        tag(content, "rehearsal", value, enclosure="square")
    else:
        tag(content, "words", value, **{"font-style": "italic"})
    if offset:
        tag(direction, "offset", offset)
    if staff:
        tag(direction, "staff", staff)
    place = next((i for i,n in enumerate(measure) if n.tag in ("note","backup","forward")),len(measure))
    measure.insert(place, direction)


def _notations(note):
    marks = note.find("notations")
    return marks if marks is not None else tag(note, "notations")


def _multi_rests(measures):
    """Group consecutive silent bars without swallowing rehearsal or tempo cues."""
    group = []

    def close():
        if len(group) > 1:
            first = group[0]
            attrs = first.find("attributes")
            if attrs is None:
                attrs = ET.Element("attributes")
                first.insert(0, attrs)
            style = tag(attrs, "measure-style")
            tag(style, "multiple-rest", len(group), **{"use-symbols": "no"})
        group.clear()

    for measure in measures.values():
        notes = measure.findall("note")
        silent = (notes and all(n.find("rest[@measure='yes']") is not None for n in notes)
                  and measure.find(".//fermata") is None)
        if not silent or any(measure.find(k) is not None for k in ("direction","attributes","print")):
            close()
        if silent:
            group.append(measure)
    close()


def _pitched(measure):
    return [n for n in measure.findall("note") if n.find("rest") is None and n.find("chord") is None]


def _slur(measures, item, name):
    """Use optional zero-based note indices, ignoring rests and chord members."""
    bar, end, *anchors = item
    if len(anchors) not in (0, 2):
        raise ValueError("Slurs require two bars and optionally two note indices")
    start_index, end_index = anchors or (0, -1)
    first, last = _pitched(measures[bar]), _pitched(measures[end])
    try:
        start_note, end_note = first[start_index], last[end_index]
    except (TypeError, IndexError) as exc:
        raise ValueError(f"Empty slur on {name} at {bar}–{end}") from exc
    if bar > end or (bar == end and first.index(start_note) >= last.index(end_note)):
        raise ValueError(f"Empty slur on {name} at {bar}–{end}")
    tag(_notations(start_note),"slur",type="start",number="1")
    tag(_notations(end_note),"slur",type="stop",number="1")


def _wedge(measures, item, staff):
    """Optional offsets are in divisions from the start of each printed bar."""
    bar, end, kind, *positions = item
    if len(positions) not in (0, 2):
        raise ValueError("Hairpins need start and stop offsets together")
    a, b = positions or (0, 0)
    if (bar, a) >= (end, b) or kind not in ("crescendo","diminuendo"):
        raise ValueError("Hairpins need increasing positions and a direction")
    _direction(measures[bar],"wedge",kind,above=False,staff=staff,offset=a)
    _direction(measures[end],"wedge","stop",above=False,staff=staff,offset=b)


def _percussion(entry, part, number):
    """Use a single-line percussion staff and the instrument's 1-based MIDI key."""
    if not 1 <= number <= 128:
        raise ValueError("An unpitched instrument needs a MIDI key in 1..128")
    midi = entry.find("midi-instrument")
    midi.find("midi-channel").text = "10"
    midi.remove(midi.find("midi-program"))
    tag(midi, "midi-unpitched", number)
    attrs = part.find("measure/attributes")
    clef = attrs.find("clef")
    clef.find("sign").text = "percussion"
    clef.find("line").text = "3"
    tag(tag(attrs, "staff-details"), "staff-lines", 1)
    for pitched in part.findall("measure/note/pitch"):
        pitched.tag = "unpitched"
        for child in list(pitched):
            if child.tag=="alter":
                pitched.remove(child)
            else:
                child.tag = "display-" + child.tag
    for note in part.findall("measure/note[unpitched]"):
        position = next((i for i,n in enumerate(note) if n.tag in ("staff","beam","notations")),len(note))
        head=ET.Element("notehead")
        head.text="x"
        note.insert(position,head)


def apply(root, score):
    """Add rehearsal letters, dynamics and phrasing after pitches have been engraved."""
    for rate in root.findall(".//metronome/per-minute"):
        if rate.text.endswith(".0"):
            rate.text = rate.text[:-2]
    parts = root.findall("part")
    entries = root.findall("part-list/score-part")
    for index,(entry, part, data) in enumerate(zip(entries,parts,score["parts"],strict=True)):
        if data.get("abbreviation"):
            short = ET.Element("part-abbreviation")
            short.text = data["abbreviation"]
            entry.insert(1, short)
        if "unpitched" in data:
            _percussion(entry,part,int(data["unpitched"]))
        measures={int(m.get("number")):m for m in part.findall("measure")}
        if data.get("keyless"):
            for measure in measures.values():
                attrs = measure.find("attributes")
                if attrs is not None and attrs.find("key") is not None:
                    attrs.remove(attrs.find("key"))
                    if not len(attrs):
                        measure.remove(attrs)
        if len(parts) == 1:
            for bar in data.get("page_turns", []):
                measures[bar].insert(0, ET.Element("print", {"new-page":"yes"}))
        double = part.find("measure/attributes/staves") is not None
        if not index:
            for bar, text in score.get("rehearsals",[]):
                _direction(measures[bar],"rehearsal",text,system=True)
            for bar,text in score.get("instructions",[]):
                measure = measures[bar]
                metronome = next((d for d in measure.findall("direction")
                                  if d.find("direction-type/metronome") is not None), None)
                if metronome is None:
                    _direction(measure,"words",text,system=True)
                else:
                    marking = ET.Element("direction-type")
                    tag(marking, "words", text, **{"font-weight":"bold"})
                    metronome.insert(0,marking)
                    metronome.set("system","only-top")
        for bar, mark, *offset in data.get("dynamics",[]):
            _direction(measures[bar],"dynamic",mark,above=False,
                       offset=offset[0] if offset else 0, staff=1 if double else None)
        for bar, text in data.get("instructions",[]):
            _direction(measures[bar],"words",text,staff=1 if double else None)
        for item in data.get("hairpins",[]):
            _wedge(measures, item, 1 if double else None)
        for item in data.get("slurs",[]):
            _slur(measures, item, data["name"])
        for bar in data.get("breaths",[]):
            last=_pitched(measures[bar])[-1]
            tag(tag(_notations(last),"articulations"),"breath-mark")
        for bar in data.get("tremolo",[]):
            for n in _pitched(measures[bar]):
                tag(tag(_notations(n),"ornaments"),"tremolo",3,type="single")
        for bar in data.get("accents",[]):
            note=_pitched(measures[bar])[0]
            tag(tag(_notations(note),"articulations"),"accent")
        for bar in score.get("fermatas",[]):
            first_voice = [n for n in measures[bar].findall("note")
                           if n.findtext("voice")=="1" and n.find("chord") is None]
            if first_voice:
                tag(_notations(first_voice[-1]),"fermata",type="upright")
        # Diatonic respellings are deliberately explicit. They are logged as
        # written note names and checked against the sounding pitch below.
        for bar, old, new in data.get("spelling", []):
            _respell(measures[bar], old, new)
        if score.get("multi_rests") and len(parts) == 1:
            _multi_rests(measures)


def _respell(measure, old, new):
    chroma = {"C":0,"D":2,"E":4,"F":5,"G":7,"A":9,"B":11}
    sign = {"b":-1,"":0,"#":1}
    before = chroma[old[0]] + sign[old[1:]]
    after = chroma[new[0]] + sign[new[1:]]
    if (before-after)%12:
        raise ValueError(f"Spelling {new} would change pitch {old}")
    for pitch in measure.findall("note/pitch"):
        if pitch.findtext("step")!=old[0] or int(pitch.findtext("alter","0"))!=sign[old[1:]]:
            continue
        octave=int(pitch.findtext("octave")) + (before-after)//12
        pitch.clear()
        tag(pitch,"step",new[0])
        if new[1:]:
            tag(pitch,"alter",sign[new[1:]])
        tag(pitch,"octave",octave)
