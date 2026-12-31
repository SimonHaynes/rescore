"""Concert MIDI ranges. 'shift' is the interval from sounding to written pitch."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Instrument:
    name: str
    short: str
    program: int
    low: int
    high: int
    center: int
    clef: str = "G"
    shift: int = 0
    breath: bool = True

    def limits(self, ability):
        width = {"beginner": 7, "intermediate": 11, "advanced": 48}[ability]
        return max(self.low, self.center - width), min(self.high, self.center + width)


I = Instrument
PARTS = {
    "fl": I("Flute", "Fl.", 74, 60, 94, 76),
    "ob": I("Oboe", "Ob.", 69, 58, 88, 71),
    "cl": I("Clarinet in B♭", "Cl.", 72, 50, 87, 66, shift=2),
    "hn": I("Horn in F", "Hn.", 61, 40, 72, 56, shift=7),
    "bn": I("Bassoon", "Bsn.", 71, 34, 70, 49, "F"),
    "t1": I("Trumpet 1 in B♭", "Tpt. 1", 57, 54, 80, 67, shift=2),
    "t2": I("Trumpet 2 in B♭", "Tpt. 2", 57, 54, 78, 62, shift=2),
    "tb": I("Trombone", "Tbn.", 58, 40, 69, 52, "F"),
    "tu": I("Tuba", "Tba.", 59, 28, 56, 40, "F"),
    "v1": I("Violin I", "Vln. I", 49, 55, 96, 76, breath=False),
    "v2": I("Violin II", "Vln. II", 49, 55, 88, 69, breath=False),
    "va": I("Viola", "Vla.", 49, 48, 81, 60, "C", breath=False),
    "vc": I("Violoncello", "Vc.", 49, 36, 72, 51, "F", breath=False),
    "cb": I("Double Bass", "Cb.", 49, 28, 53, 38, "F", 12, False),
    "rh": I("Piano", "Pno.", 1, 55, 96, 72, breath=False),
    "lh": I("Piano", "Pno.", 1, 28, 54, 45, "F", breath=False),
}
ENSEMBLES = {
    "wind-quintet": ["fl", "ob", "cl", "hn", "bn"],
    "brass-quintet": ["t1", "t2", "hn", "tb", "tu"],
    "orchestra": [
        "fl",
        "ob",
        "cl",
        "bn",
        "hn",
        "t1",
        "tb",
        "v1",
        "v2",
        "va",
        "vc",
        "cb",
    ],
    "piano": ["rh", "lh"],
}
LEVELS = {"advanced": 1, "intermediate": 2, "beginner": 4}
