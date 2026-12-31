"""Sounding pitch ranges for automatic recognition and full-score review."""

# Program, approximate sounding register, section. Training references use
# concert pitch. Transpose only when writing the player-facing score.
ORCHESTRA = {
    "flute": (73, 60, 99, "woodwind"),
    "oboe": (68, 58, 91, "woodwind"),
    "clarinet": (71, 50, 91, "woodwind"),
    "bassoon": (70, 34, 75, "woodwind"),
    "horn": (60, 34, 77, "brass"),
    "trumpet": (56, 52, 86, "brass"),
    "trombone": (57, 34, 74, "brass"),
    "violin": (40, 55, 99, "strings"),
    "viola": (41, 48, 88, "strings"),
    "cello": (42, 36, 81, "strings"),
    "contrabass": (43, 28, 65, "strings"),
}
