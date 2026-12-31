"""Fit temporal pitch and voice classifiers on the original 70 training recordings."""

import json
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import save_file

from rescore.transcriber.networks import VoiceNet, context_features, voice_probabilities
from benchmarks import bsed, harmonics


def sample(path, full):
    args, y = harmonics.inputs(path, full)
    bottom, inner = harmonics.extrema(y)
    return context_features(*args), np.stack([y, bottom, inner], axis=-1).astype(
        np.float32
    )


def train(paths, full):
    torch.manual_seed(42)
    rng = np.random.default_rng(42)
    data = [sample(p, full) for p in paths if not bsed.is_test(p)]
    assert len(data) == 70
    net = VoiceNet(data[0][0].shape[-1]).to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(net.parameters(), lr=0.009)
    for i in range(720):
        batch = [data[j] for j in rng.integers(0, len(data), 6)]
        starts = [rng.integers(0, len(x) - 64) for x, _ in batch]
        x, y = [
            torch.from_numpy(
                np.stack(
                    [row[k][a : a + 64] for row, a in zip(batch, starts, strict=True)]
                )
            )
            for k in range(2)
        ]
        logits = net(x)[:, 6:-6]
        loss = torch.nn.functional.binary_cross_entropy_with_logits(
            logits, y[:, 6:-6], pos_weight=torch.tensor([1.5, 2.0, 1.5])
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
        if i in (420, 610):
            opt.param_groups[0]["lr"] *= 0.35
    return net.eval()


def main():
    torch.set_num_threads(3)
    cache = Path.home() / ".cache/rescore/v6"
    paths = [cache / (p.stem + ".npz") for p in bsed.recordings("data/BSED_1.0")]
    if not all(p.exists() for p in paths):
        harmonics.prepare(Path("data/BSED_1.0"), cache)
    for full in (False, True):
        net = train(paths, full)
        if full:
            save_file(
                {k: v.contiguous() for k, v in net.state_dict().items()},
                "data/voices.safetensors",
            )
        results = []
        for path in paths:
            if not bsed.is_test(path):
                continue
            x, y = sample(path, full)
            prob = voice_probabilities(net, x)
            pred = prob[:, :, 0] >= 0.5
            stats = harmonics.measure(pred, y[:, :, 0])
            best = prob[:, :, 1].argmax(1)
            lowest = (np.arange(76) == best[:, None]) & (
                prob[:, :, 1].max(1, keepdims=True) > 0.25
            )
            for key, k, est in [
                ("lowest_head", 1, lowest),
                ("interior_head", 2, prob[:, :, 2] >= 0.5),
            ]:
                ref = y[:, :, k].astype(bool)
                stats[key] = 2 * (est & ref).sum() / max(1, est.sum() + ref.sum())
            results.append(stats)
        print(
            json.dumps(
                dict(
                    method="voices_and_harmonics" if full else "voices",
                    count=len(results),
                    **{
                        k: round(float(np.mean([r[k] for r in results])) * 100, 2)
                        for k in results[0]
                    },
                )
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
