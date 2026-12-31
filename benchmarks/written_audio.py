"""Prepare restartable frozen audio evidence for the eight full BSD movements."""

import argparse
import csv
import json
import time
from pathlib import Path

import torch

from rescore.transcriber import pretrained
from rescore.transcriber.audio import decode

ROOT = Path("data/BSD_public_domain")
WORK = Path("output/written")


def prepare(root, work, status):
    with (root / "manifest.csv").open(encoding="utf-8", newline="") as stream:
        paths = [root / row["audio"] for row in csv.DictReader(stream)]
    if not pretrained.ready():
        raise ValueError("Install the pretrained extra and local Dettato weights")
    for path in sorted(paths, key=lambda p: p.stat().st_size):
        start = time.monotonic()
        audio = decode(path)
        dest = pretrained.map_path(audio, pretrained.assets())
        record = work / "audio" / (path.stem + ".json")

        def report(done, total, *, complete=False):
            state = {
                "recording": path.stem, "frames": done, "total": total,
                "cache": str(dest), "complete": complete,
            }
            print(json.dumps({**state, "elapsed": round(time.monotonic() - start, 1)}),
                  flush=True)
            if not status:
                record.parent.mkdir(exist_ok=True, parents=True)
                temp = record.with_suffix(".tmp")
                temp.write_text(json.dumps(state, indent=2) + "\n")
                temp.replace(record)

        if status:
            maps = pretrained.cached_evidence(audio, dest)
            if maps is not None:
                report(len(maps), len(maps), complete=True)
            elif record.is_file():
                old = json.loads(record.read_text())
                if old.get("complete") or old.get("cache") != str(dest):
                    print(path.stem, "cache changed or damaged, resume needed", flush=True)
                else:
                    print(json.dumps(old), flush=True)
            else:
                print(path.stem, "pending", flush=True)
        else:
            maps = pretrained.cached_maps(audio, progress=report)
            report(len(maps), len(maps), complete=True)
            del maps


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--work", type=Path, default=WORK)
    parser.add_argument("--threads", type=int, default=3)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--status", action="store_true")
    action.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    prepare(args.root, args.work, args.status)


if __name__ == "__main__":
    main()
