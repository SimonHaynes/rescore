"""Instrument-labelled notes from MuScriptor, with a second listen per recording."""

import hashlib
import json
import os
import subprocess
from collections import defaultdict
from pathlib import Path

CACHE = Path.home() / ".cache/rescore"
PYTHON = CACHE / "muscriptor-env/bin/python"
WORKER = Path(__file__).with_name("muscriptor_worker.py")
VERSION = "2"  # Change this whenever the worker would write different notes


def ready():
    return PYTHON.is_file()


def listen(path, model="medium", instruments=None, threads=6):
    """Transcribe once per audio file, model and instrument list."""
    path = Path(path)
    instruments = sorted(instruments or [])
    key = hashlib.sha256(path.read_bytes())
    key.update(VERSION.encode())
    key.update(json.dumps([model, instruments]).encode())
    dest = CACHE / "muscriptor" / (key.hexdigest() + ".json")
    if not dest.is_file():
        if not ready():
            raise ValueError(f"Install MuScriptor in {PYTHON.parents[1]}. See README.md")
        dest.parent.mkdir(parents=True, exist_ok=True)
        command = [str(PYTHON), "-I", str(WORKER), str(path.resolve()), str(dest)]
        command += ["--model", model, "--threads", str(threads)]
        if instruments:
            command += ["--instruments", *instruments]
        done = subprocess.run(
            command, stderr=subprocess.PIPE, stdout=subprocess.DEVNULL, text=True,
            env={**os.environ, "OMP_NUM_THREADS": str(threads)}, check=False,
        )  # fmt: skip
        if done.returncode:
            raise ValueError("MuScriptor failed: " + done.stderr.strip()[-600:])
    return json.loads(dest.read_text())["notes"]


def confidence(note):
    return note["p_pitch"] * note["p_time"]


def present(notes, share=0.02, seconds=3.0):
    """Instruments with enough confident sound across the piece to be believed.

    A label that flickers on for one five-second window gets little weight here,
    which is what lets the second listen correct the first.
    """
    weight = defaultdict(float)
    for n in notes:
        length = min(n["end"] - n["start"], 2.0)
        weight[n["instrument"]] += length * confidence(n) * n["p_instrument"]
    weight.pop("drums", None)
    total = sum(weight.values())
    return sorted(k for k, w in weight.items() if w >= max(seconds, share * total))
