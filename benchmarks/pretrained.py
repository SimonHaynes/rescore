"""Generate audio-only Dettato evidence once, without reading BSED labels."""

import time

import numpy as np
import torch

from rescore.transcriber import pretrained
from rescore.transcriber.audio import decode
from benchmarks import bsed
from benchmarks.articulation import ROOT, validation

OUT = pretrained.CACHE / "maps"


def main():
    OUT.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(4)
    net = pretrained.load()
    paths = sorted(
        bsed.recordings(ROOT),
        key=lambda p: (bsed.is_test(p), p.stem[8], validation(p), p.stem),
    )
    for i, p in enumerate(paths):
        out = OUT / (p.stem + ".npz")
        if out.exists():
            continue
        now = time.perf_counter()
        maps, notes = pretrained.extract(net, decode(p))
        tmp = out.with_suffix(".tmp.npz")
        np.savez(tmp, maps=maps.astype(np.float16), **notes)
        tmp.replace(out)
        print(
            i + 1,
            p.stem,
            len(notes["pitch"]),
            round(time.perf_counter() - now, 1),
            flush=True,
        )


if __name__ == "__main__":
    main()
