"""Train a row of independently initialised multitask detectors on BSED."""

import argparse
import time
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import save_file

from rescore.transcriber import conductor, pretrained
from benchmarks import boundaries, bsed
from benchmarks.articulation import CACHE, ROOT, validation
from benchmarks.evidence import OUT
from benchmarks.listener import targets

WORK = pretrained.CACHE / "training"


def features(path, use_maps):
    with np.load(CACHE / (path.stem + ".npz")) as z:
        x = z["x"]
    maps = None
    if use_maps:
        with np.load(pretrained.CACHE / "maps" / (path.stem + ".npz")) as z:
            maps = z["maps"]
    return conductor.inputs(x, np.load(OUT / (path.stem + ".npy")), maps)


def labels(path, root):
    with np.load(CACHE / (path.stem + ".npz")) as z:
        family = z["y"]
    notes = list(boundaries.notes(root, path))
    y = targets(notes, len(family))
    prev = np.pad(y[:-4, :, 2], ((4, 0), (0, 0)))
    return np.concatenate(
        (y, (prev * y[:, :, 0])[:, :, None], family[:, :, 1:]), axis=2
    )


def paths(root, dev, training):
    if training:
        return [
            p
            for p in bsed.recordings(root)
            if not bsed.is_test(p) and not (dev and validation(p))
        ]
    return [
        p for p in bsed.recordings(root) if (validation(p) if dev else bsed.is_test(p))
    ]


def train(data, steps, seed, prefix):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = conductor.Conductor(data[0][0].shape[-1]).to(
        memory_format=torch.channels_last
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.003, weight_decay=0.03)
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        opt, 0.003, total_steps=steps, pct_start=0.09, cycle_momentum=False
    )
    w = torch.tensor([9.0, 14.0, 2.0, 15.0, 3.0, 3.0, 3.0])
    emphasis = torch.tensor([1.0, 0.85, 0.8, 0.45, 0.2, 0.2, 0.2])
    start = time.monotonic()
    for step in range(1, steps + 1):
        clips = [data[j] for j in rng.integers(len(data), size=4)]
        starts = [rng.integers(len(x) - 80 + 1) for x, _ in clips]
        x, y = [
            torch.from_numpy(
                np.stack(
                    [r[k][a : a + 80] for r, a in zip(clips, starts, strict=True)]
                ).astype(np.float32)
            )
            for k in (0, 1)
        ]
        x = x * (1 + 0.035 * torch.randn(len(x), 1, 1, x.shape[-1]))
        # Drop one acoustic view on a subset of batches. Keep the timing reference.
        if rng.random() < 0.2 and x.shape[-1] == 28:
            x[:, :, :, :2] = 0
        pred = net(x)[:, 16:-16]
        loss = torch.nn.functional.binary_cross_entropy_with_logits(
            pred, y[:, 16:-16], pos_weight=w, weight=emphasis
        )
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        schedule.step()
        if step in (1, 20, 100) or step % 200 == 0 or step == steps:
            print(
                prefix.name,
                step,
                round(float(loss.detach()), 5),
                round(time.monotonic() - start, 1),
                flush=True,
            )
        if step in (steps // 2, steps):
            dest = Path(f"{prefix}-{step}.safetensors")
            tmp = dest.with_suffix(".part")
            save_file(conductor.save_state(net), str(tmp))
            tmp.replace(dest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dev", action="store_true")
    parser.add_argument("--maps", action="store_true")
    parser.add_argument("--steps", type=int, default=1600)
    parser.add_argument("--seeds", type=int, nargs="+", default=[41, 67, 107])
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    WORK.mkdir(exist_ok=True, parents=True)
    recordings = paths(ROOT, args.dev, True)
    print("Fitting", len(recordings), "recordings", flush=True)
    data = [
        (features(p, args.maps).astype(np.float16), labels(p, ROOT).astype(np.float16))
        for p in recordings
    ]
    for seed in args.seeds:
        prefix = (
            WORK
            / f"{'dev' if args.dev else 'full'}-{'maps' if args.maps else 'raw'}-{seed}"
        )
        if not Path(f"{prefix}-{args.steps}.safetensors").exists():
            train(data, args.steps, seed, prefix)


if __name__ == "__main__":
    main()
