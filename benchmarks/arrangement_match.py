"""Compare rendered score notes to the same proposed backing lines in both drafts.

This measures retention, including coincidental matches. It cannot measure
transcription accuracy. Register changes keep pitch class. For piano either
pitch in the accompanying hand can match.
"""

import json
from pathlib import Path

from rescore.score.sheet import DIV


def match(sheet, label, notes):
    played = {(i, p % 12) for t, d, p in notes for i in range(t, t + d)}
    width = sheet["meter"] * DIV
    source = {
        (i * width + x, p % 12)
        for i, b in enumerate(sheet["bars"])
        for t, d, p in b[label]
        for x in range(t, t + d)
    }
    return len(source & played), len(source)


def main():
    totals = {}
    for work in sorted(Path("output").glob("*/*-v6.work")):
        sheet = json.loads((work / "sheet.json").read_text())
        roles = json.loads((work / "plan.json").read_text())["sections"][0]["roles"]
        keys = {v: k for k, v in roles.items()}
        row = {"recording": work.parent.name}
        for label, role in [("bass", "bass"), ("response", "inner")]:
            player = keys.get(role, keys.get("keyboard"))
            row[role] = player
            for version in ("v5", "v6"):
                path = (
                    work.with_name(work.name.replace("-v6.", f"-{version}."))
                    / "score.json"
                )
                score = json.loads(path.read_text())
                hits, n = match(sheet, label, score["parts"][player]["notes"])
                key = f"{role}_{version}"
                row[key] = round(100 * hits / n, 1) if n else None
                counts = totals.setdefault(key, [0, 0])
                counts[0] += hits
                counts[1] += n
        print(json.dumps(row))
    print(
        json.dumps(
            {
                "recording": "all",
                **{
                    k: round(100 * h / n, 1) if n else None
                    for k, (h, n) in totals.items()
                },
            }
        )
    )


if __name__ == "__main__":
    main()
