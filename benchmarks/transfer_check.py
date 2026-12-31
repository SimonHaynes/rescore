"""Use the trained BSED models unchanged on the four PHENICX mixes."""

import argparse
import json

import numpy as np
import torch

from rescore.transcriber import conductor, listener, onset_fusion, pretrained
from rescore.transcriber.networks import load_models
from rescore.transcriber.transients import transients
from benchmarks import phenicx
from benchmarks.conductor_eval import native
from benchmarks.evidence import metrics, pooled
from benchmarks.independent import inputs

WORK = pretrained.CACHE


def prepare():
    transcriber = pretrained.load()
    models = load_models()
    for work in phenicx.works:
        dest = WORK / (work + ".npz")
        if dest.exists():
            continue
        audio, _ = phenicx.load(work)
        maps, notes = pretrained.extract(transcriber, audio)
        x = listener.inputs(inputs(models, audio), transients(audio))
        tmp = dest.with_suffix(".tmp.npz")
        np.savez(tmp, maps=maps.astype(np.float16), x=x.astype(np.float16), **notes)
        tmp.replace(dest)
        print(work, len(notes["pitch"]), flush=True)


def evaluate(include_net):
    params = onset_fusion.load(WORK / "fusion-full.npz")
    if include_net:
        nets, cut = conductor.load(WORK / "maps-full.safetensors")
    rows = []
    for work in phenicx.works:
        _, notes = phenicx.load(work)
        with np.load(WORK / (work + ".npz")) as z:
            x, maps = z["x"].astype(np.float32), z["maps"].astype(np.float32)
            starts = [
                (t, p)
                for t, p in zip(z["onset"], z["pitch"], strict=True)
                if 24 <= p <= 99
            ]
        score = onset_fusion.detect(maps, x, params)
        row = {
            "pretrained": native(notes, starts),
            "fusion": metrics({"notes": notes}, *np.nonzero(score)),
        }
        if include_net:
            extra = pretrained.align(maps, len(x))
            pred = conductor.predict(
                nets, np.concatenate([x, np.log1p(100 * extra)], axis=-1)
            )
            row["conductor"] = metrics(
                {"notes": notes}, *np.nonzero(conductor.detect(pred, cut))
            )
        rows.append(row)
        print(
            json.dumps(dict(work=work, **{k: pooled([v]) for k, v in row.items()})),
            flush=True,
        )
    print(
        json.dumps(
            dict(work="all", **{k: pooled([r[k] for r in rows]) for k in rows[0]})
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--ensemble", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(3)
    if args.prepare:
        prepare()
    else:
        evaluate(args.ensemble)
