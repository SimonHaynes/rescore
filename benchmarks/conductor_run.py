"""Resumable CPU run. Complete cached analyses before evaluating each split."""

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from rescore.transcriber.pretrained import CACHE

TRAIN = CACHE / "training"
MAPS = CACHE / "maps"


def run(module, *args, output=None):
    cmd = [sys.executable, "-u", "-m", "benchmarks." + module, *map(str, args)]
    print(time.ctime(), *cmd, flush=True)
    if output is None:
        subprocess.run(cmd, check=True)
    else:
        temp = output.with_suffix(".part")
        with temp.open("w") as fp:
            subprocess.run(cmd, stdout=fp, check=True)
        result = json.loads(temp.read_text().splitlines()[0])
        assert result["n"] in (20, 30)
        temp.replace(output)
        print(result, flush=True)


def wait_for(files, pid):
    while pid and not all(p.exists() for p in files):
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            break
        time.sleep(30)


def run_trial(mode, seeds, steps, worker):
    args = ["--seeds", *seeds, "--steps", steps]
    if mode == "maps":
        args.append("--maps")
    for dev in (True, False):
        split = "dev" if dev else "full"
        suffix = ["--dev"] if dev else []
        report = CACHE / f"{mode}-{split}.jsonl"
        artifact = CACHE / f"{mode}-{split}.safetensors"
        if mode == "maps" and worker:
            # The extractor processes the training and development works first.
            from benchmarks.bsed import is_test, recordings

            files = [
                MAPS / (p.stem + ".npz")
                for p in recordings(Path("data/BSED_1.0"))
                if not dev or not is_test(p)
            ]
            wait_for(files, worker)
            if not all(p.exists() for p in files):
                run("pretrained")
        weights = [
            TRAIN / f"{split}-{mode}-{seed}-{steps}.safetensors" for seed in seeds
        ]
        if not all(p.exists() for p in weights):
            run("conductor", *suffix, *args)
        run("conductor_eval", *suffix, *args, "--output", artifact, output=report)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--raw-worker", type=int)
    ap.add_argument("--map-worker", type=int)
    args = ap.parse_args()
    CACHE.mkdir(exist_ok=True, parents=True)
    if args.raw_worker:
        wait_for([TRAIN / "dev-raw-41-1600.safetensors"], args.raw_worker)
    run_trial("raw", [41], 1600, None)
    if not args.map_worker:
        run("pretrained")
    run_trial("maps", [41, 67], 1200, args.map_worker)
    print("Finished both held-out comparisons", flush=True)


if __name__ == "__main__":
    main()
