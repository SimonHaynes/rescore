"""Build an offline, randomised comparison of saved drafts using their bar clocks."""

import argparse
import json
from itertools import accumulate
from pathlib import Path
from urllib.parse import quote

ROOT = Path("output")


def entries(transfer=False):
    for name in [
        "Sailing By",
        "We Built This City Snip",
        "Brideshead Revisited",
        "WIlde",
    ]:
        folder = ROOT / name
        entry = {"title": name, "audio": {}}
        versions = ["v8", "v9", "v10"]
        if transfer:
            versions.append("v11")
        for version in versions:
            (work,) = folder.glob(f"*-{version}.work")
            score = json.loads((work / "score.json").read_text())
            sheet = json.loads((work / "sheet.json").read_text())
            width = sheet["meter"]
            times = list(accumulate(score["beat_durations"], initial=0.0))[::width]
            mp3 = work.with_suffix(".mp3")
            if not mp3.exists():
                raise FileNotFoundError(mp3)
            entry["audio"][version] = [
                quote(str(mp3.relative_to(ROOT))),
                [round(t, 3) for t in times],
            ]
            entry["audio"]["source"] = [
                quote("../examples/" + name + ".mp3"),
                sheet["beats"][::width],
            ]
        yield entry


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--transfer",
        action="store_true",
        help="Include version 11 in a separate comparison page",
    )
    args = parser.parse_args()
    template = Path(__file__).with_suffix(".html").read_text()
    output = ROOT / ("compare-v11.html" if args.transfer else "compare.html")
    if args.transfer:
        template = template.replace(
            "<!-- TRANSFER -->",
            '<option value="v10,v11">Versions 10 and 11 · Transfer learning</option><option value="v8,v11">Versions 8 and 11 · Transfer learning</option>',
        )
    output.write_text(
        template.replace("/* RECORDINGS */", json.dumps(list(entries(args.transfer)))),
        encoding="utf-8",
    )
    print(output)


if __name__ == "__main__":
    main()
