"""XML construction and diatonic spelling shared by both score writers."""

import xml.etree.ElementTree as ET
from collections import Counter
from functools import lru_cache


def part_names(parts):
    """Number repeated desks identically in review and print, preserving explicit names."""
    raw = [
        str(part.get("name", part.get("id", "part"))) if isinstance(part, dict) else None
        for part in parts
    ]
    repeats = Counter(raw)
    used = {name for name, count in repeats.items() if count == 1}
    number = Counter()
    names = []
    for name in raw:
        if name is not None and repeats[name] > 1:
            number[name] += 1
            while f"{name} {number[name]}" in used:
                number[name] += 1
            name = f"{name} {number[name]}"
            used.add(name)
        names.append(name)
    return names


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
