"""Fill the MuScriptor cache in the background, two recordings at a time."""

import argparse
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import soundfile as sf

from rescore.transcriber import labelled

ORCHESTRA = [
    "violin", "viola", "cello", "contrabass", "flutes", "oboe", "clarinet",
    "bassoon", "french_horn", "trumpet", "trombone", "tuba", "timpani",
]  # fmt: skip
ROOT = Path.home() / ".cache/rescore/muscriptor/audio"


def phenicx(work):
    """Write the summed stems once so that every run sees identical bytes."""
    from benchmarks import part_data

    path = ROOT / f"{work}.wav"
    if not path.is_file():
        path.parent.mkdir(parents=True, exist_ok=True)
        sf.write(path, part_data.phenicx(work)[0], 22050)
    return path


def job(path, instruments, threads, model="medium", again=False):
    began = time.time()
    notes = labelled.listen(path, model, instruments, threads)
    spent = round(time.time() - began)
    counts = Counter(n["instrument"] for n in notes)
    print(path.name, f"{spent}s", dict(counts.most_common()), flush=True)
    present = labelled.present(notes)
    print("  present:", present, flush=True)
    if again and present:
        job(path, present, threads, model)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audio", nargs="*", type=Path)
    parser.add_argument("--phenicx", nargs="*", default=[])
    parser.add_argument("--orchestra", action="store_true")
    parser.add_argument("--rendered", nargs="*", default=[], help="dev and/or test")
    parser.add_argument("--model", default="medium")
    parser.add_argument("--again", action="store_true", help="Listen a second time")
    parser.add_argument("--instruments", nargs="+", help="Allow only these")
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument("--threads", type=int, default=3)
    args = parser.parse_args()
    paths = [*args.audio, *map(phenicx, args.phenicx)]
    if args.rendered:
        from benchmarks import part_data

        for split in args.rendered:
            paths += [Path(audio) for audio, _ in part_data.rendered_set(split, 16)]
    chosen = args.instruments or (ORCHESTRA if args.orchestra else None)
    with ThreadPoolExecutor(args.jobs) as pool:
        options = (chosen, args.threads, args.model, args.again)
        for done in [pool.submit(job, p, *options) for p in paths]:
            done.result()


if __name__ == "__main__":
    main()
