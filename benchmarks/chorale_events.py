"""Read the small, monophonic event representation used by the chorale pilot."""

import itertools
from pathlib import Path
from typing import TypeAlias

from music21 import chord, converter, corpus, note, stream

Event: TypeAlias = tuple[float, float, int]


def sources() -> list[Path]:
    """Return the canonical Bach MusicXML files in the installed corpus."""

    bach = Path(corpus.__file__).resolve().parent / "bach"
    # ``-sc`` files are alternate, usually reduced, copies of a work in the
    # corpus.  Keeping the ordinary file makes the pilot deterministic.
    return sorted(
        path for path in bach.glob("bwv*.mxl") if not path.stem.endswith("-sc")
    )


def _line(part: stream.Part) -> list[Event] | None:
    """Extract one part, or return None when it is not monophonic."""

    # Multiple voices are polyphonic even if a particular passage happens not
    # to overlap.  Chords are likewise not representable by one MIDI pitch.
    if len(part.getElementsByClass(stream.Voice)) > 1:
        return None

    cleaned = part.stripTies(inPlace=False)
    events: list[Event] = []
    for element in cleaned.flatten().notesAndRests:
        if isinstance(element, chord.Chord):
            return None
        if isinstance(element, note.Unpitched):
            return None
        if not isinstance(element, note.Note):
            continue
        if element.duration.isGrace:
            continue
        duration = float(element.duration.quarterLength)
        if duration <= 0:
            continue
        events.append((float(element.offset), duration, int(element.pitch.midi)))

    events.sort(key=lambda event: event[0])
    if any(
        start < previous_start + previous_duration
        for (previous_start, previous_duration, _), (start, _, _) in itertools.pairwise(
            events
        )
    ):
        return None
    return events


def lines(path: Path) -> list[list[Event]]:
    """Parse *path* and return its non-empty monophonic parts as events."""

    score = converter.parse(path, forceSource=True)
    parts = score.parts if score.parts else stream.Stream([score])
    result: list[list[Event]] = []
    for part in parts:
        extracted = _line(part)
        if extracted:
            result.append(extracted)
    return result
