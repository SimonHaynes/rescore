"""Train a proposal network independently of the previous BSED models."""

import argparse
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import save_file
from scipy.ndimage import maximum_filter1d

from rescore.transcriber import listener
from rescore.transcriber.orchestral import STEP
from benchmarks import boundaries, bsed
from benchmarks.articulation import CACHE, ROOT, validation
from benchmarks.evidence import OUT

WORK = OUT.parent / "v9"


def acoustic(path):
    with np.load(CACHE / (path.stem + ".npz")) as z:
        return listener.inputs(z["x"], np.load(OUT / (path.stem + ".npy")))


def targets(notes, n):
    y = np.zeros((n, 76, 3), np.float32)
    for a, b, p in notes:
        p = int(p)
        if a < 0 or b <= a or not 24 <= p <= 99:
            continue
        i = round(a / STEP)
        if i >= n:
            continue
        y[i : max(i + 1, round(b / STEP)), p - 24, 2] = 1
        ids = np.arange(max(0, i - 3), min(n, i + 4))
        d = abs(ids * STEP - a)
        y[ids, p - 24, 0] = np.maximum(y[ids, p - 24, 0], d <= 0.045)
        y[ids, p - 24, 1] = np.maximum(
            y[ids, p - 24, 1], np.exp(-0.5 * (d / 0.020) ** 2)
        )
    return y


def sample(x, notes):
    y = targets(notes, len(x))
    nonzero = np.argwhere(maximum_filter1d(y[:, :, 2], 7, axis=0) > 0)
    return x, y, nonzero


def train(data, steps=950, seed=44, pretrain=None):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = listener.Listener()
    opt = torch.optim.AdamW(net.parameters(), lr=0.006)
    weight = torch.tensor([5.0, 5.0, 1.0])
    for i in range(steps):
        pool = pretrain if pretrain and i < steps // 2 else data
        xx, yy = [], []
        for ix in rng.integers(0, len(pool), 6):
            x, y, active = pool[ix]
            a, p = active[rng.integers(0, len(active), 16)].T.copy()
            p[8:] = rng.integers(0, 76, 8)
            a[8:] = rng.integers(0, len(x), 8)
            ids = (
                a[:, None] + rng.integers(-9, 10, (16, 1)) + np.arange(-22, 23)
            ).clip(0, len(x) - 1)
            xx.append(x[ids, p[:, None]])
            yy.append(y[ids, p[:, None]])
        batch = torch.from_numpy(np.concatenate(xx).astype(np.float32))
        logits = net(batch)[:, 10:-10]
        truth = torch.from_numpy(np.concatenate(yy))[:, 10:-10]
        loss = torch.nn.functional.binary_cross_entropy_with_logits(
            logits, truth, pos_weight=weight
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
        if i in (int(steps * 0.65), int(steps * 0.9)):
            opt.param_groups[0]["lr"] *= 0.35
    return net.eval()


def run(root, dev):
    paths = [
        p
        for p in bsed.recordings(root)
        if not bsed.is_test(p) and not (dev and validation(p))
    ]
    data = [sample(acoustic(p), boundaries.notes(root, p)) for p in paths]
    print("Training on", len(paths), "recordings", flush=True)
    model = train(data)
    path = WORK / "dev.safetensors" if dev else listener.WEIGHTS
    save_file(model.state_dict(), str(path))
    print(path, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--dev", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    WORK.mkdir(parents=True, exist_ok=True)
    run(args.root, args.dev)
