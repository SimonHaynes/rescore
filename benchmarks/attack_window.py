"""Train the independent short-window attack specialist on BSED candidates."""

import numpy as np
import torch
from safetensors.torch import save_file

from rescore.transcriber import attack_window as window
from rescore.transcriber.orchestral import STEP
from benchmarks import bsed
from benchmarks.articulation import CACHE, ROOT, validation
from benchmarks.evidence import OUT, read


def patches(row):
    name = row["name"]
    with np.load(CACHE / (name + ".npz")) as z:
        x = z["x"]
    flux = np.load(OUT / (name + ".npy"))
    return window.windows(x, flux, row["t"], row["j"])


def labels(row):
    t, j = row["t"], row["j"]
    times = (t[:, None] + window.OFFSETS) * STEP
    y = np.zeros((len(t), 7, 2), np.float32)
    for pitch in np.unique(j):
        ref = np.array(sorted(a for a, b, p in row["notes"] if p == pitch + 24))
        if not len(ref):
            continue
        cols = j == pitch
        pos = np.searchsorted(ref, times[cols])
        dist = np.minimum(
            abs(times[cols] - ref[pos.clip(max=len(ref) - 1)]),
            abs(times[cols] - ref[(pos - 1).clip(min=0)]),
        )
        y[cols, :, 0] = dist <= 0.05000001
        y[cols, :, 1] = np.exp(-0.5 * (dist / 0.022) ** 2)
    return y


def train(root, dev, seed=123):
    torch.set_num_threads(2)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    data = [
        read(p, root)
        for p in bsed.recordings(root)
        if not bsed.is_test(p) and not (dev and validation(p))
    ]
    x = np.vstack([patches(r) for r in data])
    y = np.vstack([labels(r) for r in data])
    net = window.WindowNet()
    opt = torch.optim.AdamW(net.parameters(), lr=0.005)
    for i in range(630):
        idx = rng.integers(0, len(x), 256)
        batch = torch.from_numpy(x[idx].astype(np.float32))
        logits = net(batch)
        loss = torch.nn.functional.binary_cross_entropy_with_logits(
            logits, torch.from_numpy(y[idx]), weight=torch.tensor([1.0, 0.5])
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
        if i in (360, 530):
            opt.param_groups[0]["lr"] *= 0.35
    return net.eval()


def main(root):
    for dev in (True, False):
        net = train(root, dev)
        path = OUT / "window-dev.safetensors" if dev else window.WEIGHTS
        save_file(net.state_dict(), str(path))
        print(path, flush=True)


if __name__ == "__main__":
    main(ROOT)
