"""Fit the local Orchset melody and BSED simultaneous-parts models."""

from pathlib import Path

import numpy as np
import torch
from safetensors.torch import save_file
from torch import nn

from rescore.transcriber.audio import decode, predict
from rescore.transcriber.networks import Net
from rescore.transcriber.orchestral import PITCHES, STEP, features
from rescore.transcriber.salience import harmonic_salience
from benchmarks import bsed, orchset


def orchset_frames(path, cache=None):
    """Cache acoustic predictions only. No annotation files enter inference."""
    cache = Path(cache or Path.home() / ".cache/rescore/bench")
    raw = cache / (path.stem + ".npz")
    peaks = raw.with_suffix(".npy")
    if raw.exists() and peaks.exists():
        with np.load(raw) as z:
            return z["y"], z["n"], z["o"], np.load(peaks)
    audio = decode(path)
    notes, attacks = predict(audio)
    h = harmonic_salience(audio, len(notes))
    cache.mkdir(parents=True, exist_ok=True)
    np.savez(raw, y=audio, n=notes, o=attacks)
    np.save(peaks, h)
    return audio, notes, attacks, h


def melody_labels(times, frequencies, n_frames):
    """Sample the 10 ms reference grid without extending its last annotation."""
    t = np.arange(n_frames) * STEP
    frames = np.rint((t - times[0]) * 100).astype(int).clip(0, len(times) - 1)
    hz = frequencies[frames]
    valid = (hz > 0) & (t <= times[-1] + 0.005) & (t >= times[0] - 0.005)
    return np.where(
        valid, np.rint(69 + 12 * np.log2(np.maximum(hz, 1) / 440)), 0
    ).astype(np.int64)


def melody_data(root="data/Orchset", cache=None):
    root = Path(root)
    result = []
    for path in sorted((root / "audio/mono").glob("*.wav")):
        if not path.name.startswith(orchset.DEVELOPMENT):
            continue
        x = features(*orchset_frames(path, cache)).astype(np.float16).astype(np.float32)
        times, frequencies = np.loadtxt(root / "GT" / (path.stem + ".mel")).T
        result.append((x, melody_labels(times, frequencies, len(x)), path.stem))
    if len(result) != 21:
        raise ValueError(f"Expected 21 Orchset development clips, got {len(result)}")
    return result


def parts_data(root="data/BSED_1.0", cache=None):
    root = Path(root)
    cache = Path(cache or Path.home() / ".cache/rescore/bf")
    result = []
    for audio_path in bsed.recordings(root):
        if bsed.is_test(audio_path):
            continue
        x, y = bsed_features(root, audio_path, cache)
        result.append((x, y, audio_path.stem))
    if len(result) != 70:
        raise ValueError(f"Expected 70 BSED training recordings, got {len(result)}")
    return result


def bsed_features(root, path, cache=None):
    """Load or extract [features, labels] for one BSED recording."""
    root, path = Path(root), Path(path)
    cache = Path(cache or Path.home() / ".cache/rescore/bf")
    cached = cache / (path.stem + ".npz")
    if not cached.exists():
        audio = decode(path)
        notes, attacks = predict(audio)
        x = features(
            audio,
            notes,
            attacks,
            harmonic_salience(audio, len(notes)),
            np.arange(24, 100),
        )
        y = bsed.reference(root, path, len(x), STEP)
        cache.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cached, x=x.astype(np.float16), y=y)
    with np.load(cached) as z:
        return z["x"].astype(np.float32), z["y"].astype(np.uint8)


def _fit_melody(data, seed):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = Net(data[0][0].shape[-1]).to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(model.parameters(), lr=0.008)
    clips = [(torch.from_numpy(x), torch.from_numpy(y - 36)) for x, y, _ in data]
    for i in range(160):
        clip_ids = rng.integers(0, len(clips), 6)
        picks = [rng.integers(0, len(clips[c][0]) - 48) for c in clip_ids]
        xx = torch.stack([clips[c][0][p : p + 48] for c, p in zip(clip_ids, picks)])
        yy = torch.stack([clips[c][1][p : p + 48] for c, p in zip(clip_ids, picks)])
        xx[:, :, :, 0] += torch.randn(6, 1, 1) * 0.23
        xx[:, :, :, 1] = xx[:, :, :, 0] ** 2
        pred = model(xx)[:, :, :, 0]
        loss = nn.functional.cross_entropy(
            pred.flatten(0, 1), yy.flatten(), ignore_index=-36
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
        if i == 125:
            opt.param_groups[0]["lr"] = 0.002
    return model


def _fit_parts(data):
    torch.manual_seed(4)
    rng = np.random.default_rng(4)
    model = Net(data[0][0].shape[-1], 4).to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(model.parameters(), lr=0.009)
    for i in range(800):
        chosen = [data[j] for j in rng.integers(0, len(data), 6)]
        starts = [rng.integers(0, len(x) - 48) for x, _, _ in chosen]
        xx = torch.stack(
            [torch.from_numpy(x[p : p + 48]) for (x, _, _), p in zip(chosen, starts)]
        )
        yy = torch.stack(
            [
                torch.from_numpy(y[p : p + 48].astype(np.float32))
                for (_, y, _), p in zip(chosen, starts)
            ]
        )
        xx[:, :, :, 0] += torch.randn(6, 1, 1) * 0.12
        xx[:, :, :, 1] = xx[:, :, :, 0] ** 2
        pred = model(xx)
        loss = nn.functional.binary_cross_entropy_with_logits(
            pred,
            yy,
            pos_weight=torch.tensor([2.0, 3.0, 4.0, 4.0]),
            weight=torch.tensor([2.0, 1.0, 1.0, 1.0]),
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
        if i in (399, 649):
            opt.param_groups[0]["lr"] *= 0.4
    return model


def main():
    torch.set_num_threads(3)
    melody = melody_data()
    parts = parts_data()
    state = {}
    for i, seed in enumerate((12, 23, 34)):
        model = _fit_melody(melody, seed)
        state.update(
            {
                f"melody{i}.{k}": v.cpu().contiguous()
                for k, v in model.state_dict().items()
            }
        )
    model = _fit_parts(parts)
    state.update(
        {f"parts.{k}": v.cpu().contiguous() for k, v in model.state_dict().items()}
    )
    state["transition"] = torch.from_numpy(transition_costs(melody).astype(np.float32))
    out = Path("data/orchestral.safetensors")
    out.parent.mkdir(parents=True, exist_ok=True)
    save_file(state, str(out))
    print(
        f"Saved {out} ({len(state)} tensors); 21 melody clips, 70 BSED recordings.",
        flush=True,
    )


def transition_costs(data):
    """Dirichlet-smoothed interval frequencies given a change, split across directions."""
    alpha = np.exp(-np.arange(64) / 4) * 40 + 0.5
    alpha[[7, 12]] += 10
    alpha[0] = 0
    for _, y, _ in data:
        d = np.abs(np.diff(y))
        valid = (d > 0) & (d < 64) & (y[1:] > 0) & (y[:-1] > 0)
        alpha += np.bincount(d[valid], minlength=64)
    prob = alpha / alpha.sum() * 0.07 / 2
    prob[0] = 0.93
    return -np.log(prob[np.abs(PITCHES[:, None] - PITCHES)])


if __name__ == "__main__":
    main()
