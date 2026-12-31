"""Predict the next note of a line: when it starts, its pitch and how long it lasts.

P(step, pitch, length | earlier notes, instrument, metre, chord)
  = P(step | ...) P(pitch | step, ...) P(length | step, pitch, ...)

A step is the distance between two note starts. A length shorter than the step
leaves a rest. Times are in 24ths of a quarter note.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

WEIGHTS = Path("data/nextnote.safetensors")
TIMES = np.array(
    [2, 3, 4, 6, 8, 9, 12, 16, 18, 24, 30, 32, 36, 42, 48, 60, 72, 84, 96, 120, 144]
    + [192, 288, 384]
)
SPAN = 24  # Largest interval in semitones. One extra class on each side.
INTERVALS = 2 * SPAN + 3
CONTEXT = 64


def time_class(ticks):
    ticks = np.maximum(np.asarray(ticks, float), 1)
    return np.abs(np.log(ticks[..., None]) - np.log(TIMES)).argmin(-1)


def interval_class(delta):
    return np.clip(np.asarray(delta), -SPAN - 1, SPAN + 1) + SPAN + 1


@dataclass
class Line:
    """One line on a score clock. `tones` gives chord-tone odds at each onset."""

    onset: np.ndarray
    length: np.ndarray
    pitch: np.ndarray
    place: np.ndarray  # Ticks since the barline
    bar: np.ndarray  # Bar length in ticks
    tones: np.ndarray  # [note, 12], absolute pitch classes
    program: int


def encode(line):
    """Turn a line into model inputs for note i and targets for note i + 1."""
    step = np.diff(line.onset, prepend=line.onset[:1])
    leap = np.diff(line.pitch, prepend=line.pitch[:1])
    rows = {
        "step": time_class(np.maximum(step, 1)),
        "leap": interval_class(leap),
        "length": time_class(line.length),
        "beat": np.minimum(line.place // 24, 11).astype(int),
        "phase": (line.place % 24 // 2).astype(int),
        "bar": np.minimum(line.bar // 12, 15).astype(int),
        "register": np.clip(line.pitch // 6, 0, 21).astype(int),
        "program": np.full(len(line.onset), line.program),
    }
    # Chord tones as seen from the preceding pitch, so transposition changes nothing.
    before = np.r_[line.pitch[:1], line.pitch[:-1]]
    columns = (before[:, None] + np.arange(12)) % 12
    rows["tones"] = np.take_along_axis(line.tones, columns, 1).astype(np.float32)
    return rows


FIELDS = {
    "step": len(TIMES),
    "leap": INTERVALS,
    "length": len(TIMES),
    "beat": 12,
    "phase": 12,
    "bar": 16,
    "register": 22,
    "program": 129,
}


def build(width=192, layers=4, heads=6, dropout=0.1):
    import torch
    from torch import nn

    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.embed = nn.ModuleDict(
                {k: nn.Embedding(n, width) for k, n in FIELDS.items()}
            )
            self.where = nn.Embedding(CONTEXT, width)
            layer = nn.TransformerEncoderLayer(
                width, heads, 3 * width, dropout, "gelu", batch_first=True,
                norm_first=True,
            )  # fmt: skip
            self.body = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
            self.norm = nn.LayerNorm(width)
            self.harmony = nn.Linear(12, width)

            def head(out):
                return nn.Sequential(
                    nn.Linear(width, width), nn.GELU(), nn.Linear(width, out)
                )

            self.step = head(len(TIMES))
            self.leap = head(INTERVALS)
            self.length = head(len(TIMES))

        def hidden(self, rows):
            x = sum(self.embed[k](rows[k]) for k in FIELDS)
            n = x.shape[1]
            x = x + self.where(torch.arange(n, device=x.device))
            mask = nn.Transformer.generate_square_subsequent_mask(n, device=x.device)
            return self.norm(self.body(x, mask=mask, is_causal=True))

        def forward(self, rows, hidden=None):
            """Logits at position i describe note i + 1."""
            h = (self.hidden(rows) if hidden is None else hidden)[:, :-1]
            nxt = {k: rows[k][:, 1:] for k in FIELDS}
            place = self.embed["beat"](nxt["beat"]) + self.embed["phase"](nxt["phase"])
            timed = h + self.embed["step"](nxt["step"]) + place
            timed = timed + self.harmony(rows["tones"][:, 1:])
            return {
                "step": self.step(h),
                "leap": self.leap(timed),
                "length": self.length(timed + self.embed["leap"](nxt["leap"])),
            }

    return Model()


def load(path=WEIGHTS):
    from safetensors.torch import load_file

    model = build()
    model.load_state_dict(load_file(str(path)))
    return model.eval()


def windows(rows, hop=CONTEXT // 2):
    """Overlapping contexts, each contributing only the notes it adds."""
    n = len(rows["step"])
    start, done = 0, 0
    while done < n - 1 or start == 0:
        stop = min(n, start + CONTEXT)
        yield start, stop, done
        done = stop - 1
        if stop == n:
            break
        start += hop


def score(model, line, memory=None):
    """Log probability of every note after the first, per factor.

    Returns arrays with one row per note. The first note has no history, so its
    entries are zero. `memory` is a Memory of this recording for the second pass.
    """
    import torch

    rows = encode(line)
    n = len(line.onset)
    predictions = {
        k: np.full((n, FIELDS[k]), -np.log(FIELDS[k]))
        for k in ("step", "leap", "length")
    }
    states = np.zeros((n, model.norm.normalized_shape[0]), np.float32)
    with torch.inference_mode():
        for a, b, done in windows(rows) if n > 1 else ():
            part = {k: torch.as_tensor(v[a:b])[None] for k, v in rows.items()}
            hidden = model.hidden(part)
            logits = model(part, hidden)
            keep = np.arange(max(done, a), b - 1)
            states[a:b][keep - a + 1] = hidden[0, keep - a].numpy()
            for k, values in logits.items():
                predictions[k][keep + 1] = torch.log_softmax(
                    values[0, keep - a], -1
                ).numpy()
    if memory is not None and n > 1:
        predictions = memory.adapt(predictions, states, line.onset)
    out = {}
    for k, logp in predictions.items():
        out[k] = logp[np.arange(n), rows[k]]
        out[k][:1] = 0
    return {
        **out,
        "leaps": predictions["leap"],
        "states": states,
        "distributions": predictions,
    }


class Memory:
    """What this recording has done so far in similar musical situations.

    Each trusted note stores the model's internal state before it and what came
    next. Similar states elsewhere in the piece vote on an uncertain note. Votes
    from the same passage are barred, so a mistake cannot confirm itself.
    """

    def __init__(self, neighbours=12, temperature=0.08, strength=4.0, apart=192):
        self.neighbours, self.temperature = neighbours, temperature
        self.strength, self.apart = strength, apart
        self.states, self.onsets, self.weights = [], [], []
        self.targets = {k: [] for k in ("step", "leap", "length")}

    def add(self, states, line, trust):
        rows = encode(line)
        keep = np.flatnonzero(np.asarray(trust)[1:] > 0) + 1
        if not len(keep):
            return
        self.states.append(states[keep])
        self.onsets.append(np.asarray(line.onset)[keep])
        self.weights.append(np.asarray(trust)[keep])
        for k in self.targets:
            self.targets[k].append(rows[k][keep])

    def freeze(self):
        if not self.states:
            return self
        s = np.concatenate(self.states)
        self._mean = s.mean(0) if len(s) > 1 else np.zeros_like(s[0])
        s = s - self._mean
        self._states = s / np.maximum(np.linalg.norm(s, axis=1, keepdims=True), 1e-6)
        self._onsets = np.concatenate(self.onsets)
        self._weights = np.concatenate(self.weights)
        self._targets = {k: np.concatenate(v) for k, v in self.targets.items()}
        return self

    def blend(self, logp, states, onset, name):
        """Treat the general model as `strength` earlier examples, then add votes."""
        return self.adapt({name: logp}, states, onset)[name]

    def adapt(self, predictions, states, onset):
        """Reuse the same trusted neighbours for all three predictions."""
        if not self.states:
            return predictions
        q = states - self._mean
        q = q / np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-6)
        near = q @ self._states.T
        near[np.abs(np.asarray(onset)[:, None] - self._onsets[None]) < self.apart] = -9
        k = min(self.neighbours, near.shape[1])
        top = np.argpartition(-near, k - 1, axis=1)[:, :k]
        close = np.take_along_axis(near, top, 1)
        vote = np.exp((close - 1) / self.temperature) * self._weights[top]
        vote[close < -1] = 0
        rows = np.repeat(np.arange(len(states)), k)
        result = {}
        for name, logp in predictions.items():
            counts = np.zeros_like(logp)
            np.add.at(counts, (rows, self._targets[name][top].ravel()), vote.ravel())
            mixed = self.strength * np.exp(logp) + counts
            result[name] = np.log(mixed / mixed.sum(1, keepdims=True))
        return result
