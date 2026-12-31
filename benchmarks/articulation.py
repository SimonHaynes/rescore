"""Train and evaluate models with explicit attacks and repeated notes on BSED."""

from pathlib import Path

import numpy as np
import torch
from safetensors.torch import save_file
from scipy.ndimage import maximum_filter1d

from rescore.transcriber import articulation as art
from rescore.transcriber.networks import load_models, part_probabilities
from rescore.transcriber.orchestral import STEP
from benchmarks import boundaries, bsed, harmonics
from benchmarks.train import bsed_features

CACHE = Path.home() / ".cache/rescore/v7"
ROOT = Path("data/BSED_1.0")


def prepare(root):
    models = load_models()
    CACHE.mkdir(exist_ok=True, parents=True)
    cache = CACHE.parent / "v6"
    paths = bsed.recordings(root)
    if not all((cache / (p.stem + ".npz")).exists() for p in paths):
        harmonics.prepare(root, cache)
    for path in paths:
        file = CACHE / (path.stem + ".npz")
        if file.is_file():
            continue
        feats, y = bsed_features(root, path)
        (prior, bp, on, c), _ = harmonics.inputs(cache / file.name, True)
        parts = part_probabilities(models, feats)
        np.testing.assert_allclose(prior, parts[:, :, 0], atol=0.0001)
        x = art.inputs(parts, bp, on, c, feats[:, :, art.SPECTRAL])
        np.savez(file, x=x.astype(np.float16), y=y)
        if "_5_" in path.stem:
            print(path.stem, flush=True)


def validation(path):
    return int(path.stem.split("_")[0][-2:]) in (3, 4, 15, 16)


def sample(path, root):
    with np.load(CACHE / (path.stem + ".npz")) as z:
        x, y = z["x"], z["y"]
    roll = y[:, :, 0]
    lowest, inner = harmonics.extrema(roll)
    starts = boundaries.reference(root, path, len(y), STEP)
    repeats = starts & np.pad(roll[:-1].astype(bool), ((1, 0), (0, 0)))
    targets = np.stack(
        (
            roll,
            lowest,
            inner,
            maximum_filter1d(starts, 3, axis=0),
            maximum_filter1d(repeats, 3, axis=0),
            *y[:, :, 1:].transpose(2, 0, 1),
        ),
        axis=-1,
    )
    return x, targets, starts


def train(root, dev):
    torch.manual_seed(17)
    rng = np.random.default_rng(17)
    paths = [
        p
        for p in bsed.recordings(root)
        if not bsed.is_test(p) and not (dev and validation(p))
    ]
    data = [sample(p, root)[:2] for p in paths]
    net = art.ArticulationNet().to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(net.parameters(), lr=0.007)
    weights = torch.tensor([1.4, 2.0, 1.4, 6.0, 12.0, 2.0, 2.5, 3.0])
    importance = torch.tensor([2.0, 1.0, 1.5, 1.75, 0.6, 0.6, 0.6, 0.6])
    for i in range(950):
        batch = [data[j] for j in rng.integers(0, len(data), 5)]
        starts = [rng.integers(0, len(x) - 76) for x, _ in batch]
        x, y = [
            torch.from_numpy(
                np.stack(
                    [row[k][a : a + 76] for row, a in zip(batch, starts, strict=True)]
                ).astype(np.float32)
            )
            for k in range(2)
        ]
        pred = net(x)[:, 12:-12]
        loss = torch.nn.functional.binary_cross_entropy_with_logits(
            pred, y[:, 12:-12], pos_weight=weights, weight=importance
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
        if i in (530, 820):
            opt.param_groups[0]["lr"] *= 0.35
    path = CACHE / "dev.safetensors" if dev else art.WEIGHTS
    save_file({k: v.contiguous() for k, v in net.state_dict().items()}, str(path))
    return net.eval()


if __name__ == "__main__":
    torch.set_num_threads(3)
    prepare(ROOT)
    train(ROOT, True)
    print("Dev ready", flush=True)
    train(ROOT, False)
    print("Full ready", flush=True)
