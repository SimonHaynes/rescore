"""XML construction and diatonic spelling shared by both score writers."""

import xml.etree.ElementTree as ET
from functools import lru_cache


def tag(node, name, value=None, **attrs):
    child = ET.SubElement(node, name, attrs)
    if value is not None:
        child.text = str(value)
    return child


@lru_cache(None)
def _spell(midi, fifths):
    # Minimize accidentals relative to the written key signature.
    choices = []
    for step, pc in zip("CDEFGAB", (0, 2, 4, 5, 7, 9, 11)):
        alter = (midi - pc + 6) % 12 - 6
        if abs(alter) > 1:
            continue
        default = int(step in "FCGDAEB"[: max(fifths, 0)]) - int(
            step in "BEADGCF"[: max(-fifths, 0)]
        )
        cost = (
            3 * abs(default - alter)
            + abs(alter)
            + 0.1 * (alter * (1 if fifths >= 0 else -1) < 0)
        )
        choices.append((cost, step, alter, (midi - alter) // 12 - 1))
    return min(choices)[1:]
