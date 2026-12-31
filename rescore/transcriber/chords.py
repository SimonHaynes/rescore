"""Probabilities over chords for every beat, learned from written scores."""

from pathlib import Path

import numpy as np

QUALITIES = {
    "maj": (0, 4, 7),
    "min": (0, 3, 7),
    "dim": (0, 3, 6),
    "7": (0, 4, 7, 10),
    "min7": (0, 3, 7, 10),
    "maj7": (0, 4, 7, 11),
    "sus4": (0, 5, 7),
}
NAMES = list(QUALITIES)
N = 12 * len(NAMES)  # Index of "no chord"
STATES = N + 1
WEIGHTS = Path("data/chords.safetensors")
_offsets = np.arange(12)
# TONES[state, pitch class]
TONES = np.array(
    [np.isin((_offsets - r) % 12, QUALITIES[q]) for q in NAMES for r in range(12)]
    + [np.zeros(12, bool)]
).astype(np.float32)


def beat_features(notes, beats):
    """Pitch-class weight per beat for all notes and for the lowest sounding one.

    Notes are (start, end, pitch, weight) in any unit shared with the beat edges.
    """
    beats = np.asarray(beats, float)
    count = len(beats) - 1
    full = np.zeros((count, 12), np.float32)
    bass = np.zeros((count, 12), np.float32)
    lowest = np.full(count, 999)
    if len(notes):
        start, end, pitch, weight = np.asarray(notes, float).T
        pitch = pitch.astype(int)
        first = np.maximum(np.searchsorted(beats, start, "right") - 1, 0)
        last = np.minimum(np.searchsorted(beats, end, "left"), count)
        # One row for every beat that each note touches.
        spans = np.maximum(last - first, 0)
        note = np.repeat(np.arange(len(start)), spans)
        beat = np.arange(len(note)) - np.repeat(np.cumsum(spans) - spans, spans)
        beat += first[note]
        a, b = beats[beat], beats[beat + 1]
        share = np.minimum(end[note], b) - np.maximum(start[note], a)
        amount = np.maximum(share / np.maximum(b - a, 1e-6), 0) * weight[note]
        np.add.at(full, (beat, pitch[note] % 12), amount)
        loud = amount > 0.2
        np.minimum.at(lowest, beat[loud], pitch[note][loud])
    for i, p in enumerate(lowest):
        if p < 999:
            bass[i, p % 12] = 1
    full /= np.maximum(full.sum(1, keepdims=True), 1e-6)
    return np.concatenate([full, bass], axis=1)


def match(features):
    """How well each beat fits every chord, from covered weight and the bass."""
    full, bass = features[..., :12], features[..., 12:24]
    size = np.maximum(TONES.sum(1), 1)
    # Reward covered weight and, more gently, chord tones that actually sound.
    present = np.minimum(full * 4, 1)
    score = full @ TONES.T + 0.45 * (present @ TONES.T) / size
    roots = np.tile(np.arange(12), len(NAMES))
    score[..., :N] += 0.15 * bass[..., roots] - 0.06 * (size[:N] == 4)
    score[..., N] = np.where(full.sum(-1) < 0.5, 2.0, 0.2)
    return score


def label(features, change=0.35):
    """Derive reference chords from complete written notes by a Viterbi path."""
    score = match(features)
    best, back = score[0], []
    for row in score[1:]:
        jump = best.max() - change
        back.append(np.where(best >= jump, np.arange(STATES), best.argmax()))
        best = np.maximum(best, jump) + row
    path = [int(best.argmax())]
    for link in reversed(back):
        path.append(int(link[path[-1]]))
    return np.array(path[::-1])


def build(width=96):
    """Correct the template match using the surrounding beats.

    Input: pitch-class weights, metre and the match itself. The match also passes
    straight to the output, so training starts from simple matching.
    """
    import torch
    from torch import nn

    class Reader(nn.Module):
        def __init__(self):
            super().__init__()
            self.inside = nn.Linear(26 + STATES, width)
            self.reader = nn.GRU(width, width, bidirectional=True, batch_first=True)
            self.out = nn.Linear(2 * width, STATES)
            self.sharpness = nn.Parameter(torch.tensor(8.0))

        def forward(self, x):
            h, _ = self.reader(torch.relu(self.inside(x)))
            return self.out(h) + self.sharpness * x[..., 26:]

    return Reader()


def inputs(features, downbeat):
    """Append whether a beat starts a bar, how much is sounding, and the match."""
    extra = np.stack([downbeat, features[:, :12].max(1)], axis=1)
    return np.concatenate([features, extra, match(features)], 1).astype(np.float32)


def load(path=WEIGHTS):
    from safetensors.torch import load_file

    model = build()
    model.load_state_dict(load_file(str(path)))
    return model.eval()


def posterior(model, features, downbeat):
    """P(chord | whole recording) for each beat, averaged over all twelve keys.

    Averaging transpositions removes any leaning towards common written keys.
    """
    import torch

    total = np.zeros((len(features), STATES))
    batch = []
    for k in range(12):
        shifted = np.concatenate(
            [np.roll(features[:, :12], k, 1), np.roll(features[:, 12:], k, 1)], 1
        )
        batch.append(inputs(shifted, downbeat))
    with torch.inference_mode():
        probs = torch.softmax(model(torch.from_numpy(np.stack(batch))), -1).numpy()
    for k in range(12):
        grid = probs[k, :, :N].reshape(-1, len(NAMES), 12)
        total[:, :N] += np.roll(grid, -k, 2).reshape(-1, N)
        total[:, N] += probs[k, :, N]
    return total / 12


def tone_probability(chances):
    """P(pitch class belongs to the chord), summing over every alternative chord."""
    return chances @ TONES
