"""Train the chord reader and the next-note model on written scores."""

import argparse
import gzip
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from rescore.transcriber import chords, nextnote

EVENTS = Path.home() / ".cache/rescore/pdmx/events"
ROOT = Path.home() / ".cache/rescore/music"
KINDS = ("step", "leap", "length", "beat", "phase", "bar", "register", "program")
MAX_LINES, MAX_NOTES = 8, 768


def beat_grid(piece):
    """Quarter-note edges restarted at every barline, and which ones are downbeats."""
    edges, downs = [], []
    bars = [*piece["bars"], piece["length"]]
    for a, b in zip(bars, bars[1:], strict=False):
        ticks = np.arange(a, b, 24)
        if len(ticks) > 1 and b - ticks[-1] < 12:
            ticks = ticks[:-1]
        edges.extend(ticks)
        downs.extend([1.0] + [0.0] * (len(ticks) - 1))
    return np.array([*edges, piece["length"]]), np.array(downs, np.float32)


def top_line(line):
    """Keep the highest note at each onset, trimmed so that the line is monophonic."""
    tops = {}
    for onset, length, pitch in line:
        if onset not in tops or pitch > tops[onset][1]:
            tops[onset] = (length, pitch)
    onsets = sorted(tops)
    nexts = [*onsets[1:], 10**9]
    return [
        (t, min(tops[t][0], n - t), tops[t][1])
        for t, n in zip(onsets, nexts, strict=True)
    ]


def as_line(piece, notes, program, tones, edges):
    onset, length, pitch = np.array(notes).T
    bars = np.array(piece["bars"])
    index = np.searchsorted(bars, onset, "right") - 1
    ends = np.r_[bars[1:], piece["length"]]
    beat = np.clip(np.searchsorted(edges, onset, "right") - 1, 0, len(tones) - 1)
    return nextnote.Line(
        onset, length, pitch, onset - bars[index], ends[index] - bars[index],
        tones[beat], program,
    )  # fmt: skip


def lines(piece, limit=MAX_LINES):
    """Melodic lines with harmony inferred from the OTHER lines only."""
    raw = [
        (128 if p["program"] is None else p["program"], line)
        for p in piece["parts"]
        for line in p["lines"]
        if line
    ]
    edges, _ = beat_grid(piece)
    if len(edges) < 3:
        return
    every = [
        chords.beat_features([(t, t + d, p, 1) for t, d, p in line], edges)
        for _, line in raw
    ]
    mass = [
        np.minimum(
            sum(d for _, d, _ in line) / max(1, piece["length"]), 4
        )
        for _, line in raw
    ]  # fmt: skip
    lowest = np.argsort([np.median([p for *_, p in line]) for _, line in raw])
    order = sorted(range(len(raw)), key=lambda i: -len(raw[i][1]))[:limit]
    for i in order:
        notes = top_line(raw[i][1])
        if len(notes) < 16:
            continue
        others = [j for j in lowest if j != i]
        if others:
            full = sum(every[j][:, :12] * mass[j] for j in others)
            sounding = full.sum(1, keepdims=True)
            full = full / np.maximum(sounding, 1e-6)
            bass = every[others[0]][:, 12:]
            tones = chords.TONES[chords.label(np.concatenate([full, bass], 1))]
        else:
            tones = np.zeros((len(edges) - 1, 12), np.float32)
        yield as_line(piece, notes, raw[i][0], tones, edges)


def read(path):
    with gzip.open(path, "rt") as fp:
        for text in fp:
            yield json.loads(text)


def prepare(path):
    """Cache one shard as flat integer arrays. Finished shards are skipped."""
    dest = ROOT / "shards" / (path.name.split(".")[0] + ".npz")
    if dest.is_file() and dest.stat().st_mtime > path.stat().st_mtime:
        return dest.name, "cached"
    rows, sizes, beats = [], [], []
    for piece in read(path):
        for line in lines(piece):
            data = nextnote.encode(line)
            n = min(len(line.onset), MAX_NOTES)
            mask = (data["tones"][:n] > 0.5) @ (1 << np.arange(12))
            rows.append(np.stack([data[k][:n] for k in KINDS] + [mask], 1))
            sizes.append(n)
        edges, downs = beat_grid(piece)
        if len(edges) > 16:
            beats.append(chord_example(piece, edges, downs, len(beats)))
    dest.parent.mkdir(parents=True, exist_ok=True)
    partial = dest.with_suffix(".tmp.npz")
    np.savez_compressed(
        partial,
        rows=np.concatenate(rows).astype(np.uint16),
        sizes=np.array(sizes),
        clean=np.concatenate([b[0] for b in beats]).astype(np.float16),
        noisy=np.concatenate([b[1] for b in beats]).astype(np.float16),
        answer=np.concatenate([b[2] for b in beats]).astype(np.uint8),
        downs=np.concatenate([b[3] for b in beats]).astype(np.uint8),
        beats=np.array([len(b[2]) for b in beats]),
    )
    partial.replace(dest)
    return dest.name, len(sizes)


def corrupt(notes, rng, scale=1.0):
    """Imitate a transcriber: missed notes, overtones, blur and stray pitches."""
    out = []
    drop = rng.uniform(0.05, 0.45) * scale
    stray = rng.uniform(0, 0.15) * scale
    for start, end, pitch, _ in notes:
        r = rng.random(4)
        weight = rng.lognormal(0, 0.6)
        shift = rng.normal(0, 1.2)
        if r[0] > drop:
            out.append((start + shift, end + rng.normal(0, 4), pitch, weight))
        if r[1] < 0.15 * scale:
            extra = rng.choice([12, 19, 24, 28, -12], p=[0.4, 0.3, 0.1, 0.1, 0.1])
            out.append((start + shift, end, pitch + extra, 0.5 * weight))
        if r[2] < stray:
            out.append((start, end, pitch + rng.integers(-3, 4), 0.6 * weight))
    return out


def chord_example(piece, edges, downs, seed):
    notes = [
        (t, t + d, p, 1)
        for part in piece["parts"]
        for line in part["lines"]
        for t, d, p in line
    ]
    limit = edges[min(len(edges) - 1, 384)]
    edges = edges[: min(len(edges), 385)]
    notes = [n for n in notes if n[0] < limit]
    rng = np.random.default_rng([seed, len(notes)])
    clean = chords.beat_features(notes, edges)
    noisy = chords.beat_features(corrupt(notes, rng), edges)
    return clean, noisy, chords.label(clean), downs[: len(edges) - 1]


def shards(split):
    found = sorted((ROOT / "shards").glob(f"{split}-*.npz"))
    if not found:
        raise FileNotFoundError(f"No {split} shards. Run --prepare first")
    return found


def note_windows(split, limit=None):
    """All lines cut into fixed contexts: [window, note, field]."""
    size = nextnote.CONTEXT
    out = []
    for path in shards(split)[:limit]:
        with np.load(path) as f:
            rows, sizes = f["rows"], f["sizes"]
        at = 0
        for n in sizes:
            line = rows[at : at + n]
            at += n
            for a in range(0, max(1, n - 8), size - 1):
                part = line[a : a + size]
                if len(part) == size:
                    out.append(part)
                elif len(part) > 8:
                    pad = np.zeros((size - len(part), rows.shape[1]), np.uint16)
                    pad[:, 0] = 999  # Marks padding, ignored by the loss
                    out.append(np.concatenate([part, pad]))
    return np.stack(out)


def tensors(batch, rng=None):
    """Unpack a batch. In training, sometimes blur or hide the harmony and history."""
    import torch

    batch = batch.astype(np.int64)
    valid = batch[:, :, 0] != 999
    tones = (batch[:, :, 8, None] >> np.arange(12) & 1).astype(np.float32)
    rows = {k: np.where(valid, batch[:, :, i], 0) for i, k in enumerate(KINDS)}
    goal = {k: rows[k].copy() for k in ("step", "leap", "length")}
    if rng is not None:
        # Chord evidence from audio is soft, so train on soft evidence too.
        trust = rng.beta(4, 1, (len(batch), batch.shape[1], 1))
        tones = trust * tones + (1 - trust) * rng.beta(1, 3, tones.shape)
        tones[rng.random(len(batch)) < 0.15] = 0
        unknown = rng.random(len(batch)) < 0.1
        rows["program"][unknown] = 128
    rows = {k: torch.from_numpy(v) for k, v in rows.items()}
    rows["tones"] = torch.from_numpy(tones.astype(np.float32))
    return rows, {k: torch.from_numpy(v) for k, v in goal.items()}, torch.tensor(valid)


def note_loss(model, batch, rng=None):
    import torch.nn.functional as F

    rows, goal, valid = tensors(batch, rng)
    logits = model(rows)
    mask = valid[:, 1:].reshape(-1)
    return {
        k: F.cross_entropy(
            v.reshape(-1, v.shape[-1])[mask], goal[k][:, 1:].reshape(-1)[mask]
        )
        for k, v in logits.items()
    }


def train_notes(minutes, batch=96, rate=1.5e-3, limit=None):
    """Train for a fixed time and checkpoint, keeping the best development model."""
    import torch
    from safetensors.torch import save_file

    torch.manual_seed(0)
    torch.set_num_threads(3)
    rng = np.random.default_rng(0)
    data = note_windows("train", limit)
    dev = note_windows("dev")
    dev = dev[np.random.default_rng(1).permutation(len(dev))[:1500]]
    print(len(data), "training windows", flush=True)
    model = nextnote.build()
    size = sum(p.numel() for p in model.parameters())
    print(f"{size / 1e6:.2f}M parameters", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=rate, weight_decay=0.02)
    began, step, best = time.time(), 0, 1e9
    order, at, check = rng.permutation(len(data)), 0, time.time()
    out = ROOT / "nextnote.safetensors"
    while (spent := (time.time() - began) / 60) < minutes:
        # Warm up briefly, then decay towards the time budget.
        scale = min(1, (step + 1) / 200) * (0.03 + 0.97 * np.cos(spent / minutes * 1.57))
        for g in opt.param_groups:
            g["lr"] = rate * scale
        if at + batch > len(order):
            order, at = rng.permutation(len(data)), 0
        losses = note_loss(model.train(), data[np.sort(order[at : at + batch])], rng)
        at += batch
        opt.zero_grad()
        sum(losses.values()).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        step += 1
        if time.time() - check > 240 or step == 20:
            value = dev_loss(model, dev)
            print(step, f"{spent:.1f}m", {k: round(v, 3) for k, v in value.items()},
                  flush=True)  # fmt: skip
            check = time.time()
            if sum(value.values()) < best:
                best = sum(value.values())
                save_file(model.state_dict(), str(out))
    value = dev_loss(model, dev)
    print("final", step, {k: round(v, 3) for k, v in value.items()})
    if sum(value.values()) < best:
        save_file(model.state_dict(), str(out))


def dev_loss(model, dev):
    import torch

    model.eval()
    with torch.inference_mode():
        parts = [note_loss(model, dev[i : i + 250]) for i in range(0, len(dev), 250)]
    return {k: float(np.mean([p[k] for p in parts])) for k in parts[0]}


def chord_data(split):
    out = []
    for path in shards(split):
        with np.load(path) as f:
            clean, noisy, answer, downs = (
                f[k] for k in ("clean", "noisy", "answer", "downs")
            )
            ends = np.cumsum(f["beats"])
        for a, b in zip(np.r_[0, ends[:-1]], ends, strict=True):
            out.append((clean[a:b], noisy[a:b], answer[a:b], downs[a:b]))
    return out


def train_chords(minutes, size=64, threads=2):
    import torch
    from safetensors.torch import save_file

    torch.manual_seed(0)
    torch.set_num_threads(threads)
    rng = np.random.default_rng(0)
    data = [d for d in chord_data("train") if len(d[2]) >= size]
    model = chords.build()
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=0.01)
    began, step, running = time.time(), 0, []
    while (spent := (time.time() - began) / 60) < minutes:
        for g in opt.param_groups:
            g["lr"] = 2e-3 * (0.03 + 0.97 * np.cos(spent / minutes * 1.57))
        xs, ys = [], []
        for i in rng.integers(len(data), size=64):
            _, noisy, answer, downs = data[i]
            a = rng.integers(len(answer) - size + 1)
            k = rng.integers(12)
            x = noisy[a : a + size].astype(np.float32)
            x = np.concatenate([np.roll(x[:, :12], k, 1), np.roll(x[:, 12:], k, 1)], 1)
            y = answer[a : a + size].astype(np.int64)
            root = y < chords.N
            y = np.where(root, y // 12 * 12 + (y % 12 + k) % 12, y)
            xs.append(chords.inputs(x, downs[a : a + size]))
            ys.append(y)
        logits = model(torch.from_numpy(np.stack(xs)))
        loss = torch.nn.functional.cross_entropy(
            logits.reshape(-1, chords.STATES), torch.from_numpy(np.stack(ys)).reshape(-1)
        )
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        step += 1
        running.append(float(loss.detach()))
        if step % 200 == 0:
            print(step, f"{spent:.1f}m", round(np.mean(running[-200:]), 3), flush=True)
    save_file(model.state_dict(), str(ROOT / "chords.safetensors"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--notes", type=float, metavar="MINUTES")
    parser.add_argument("--chords", type=float, metavar="MINUTES")
    parser.add_argument("--shards", type=int, help="Limit training shards")
    args = parser.parse_args()
    if args.prepare:
        files = sorted(EVENTS.glob("*.jsonl.gz"))
        with ProcessPoolExecutor(args.workers) as pool:
            for name, count in pool.map(prepare, files):
                print(name, count, flush=True)
    if args.chords:
        train_chords(args.chords)
    if args.notes:
        train_notes(args.notes, limit=args.shards)


if __name__ == "__main__":
    main()
