"""Time-local estimates of pitch, register, attacks, reattacks and instrument families."""

from pathlib import Path

import numpy as np
from safetensors.torch import load_file
from scipy.special import expit
from torch import nn

from .networks import _predict, context_features

WEIGHTS = Path("data/articulation.safetensors")
# Harmonic salience, then the first five partial strengths and their contrasts.
SPECTRAL = [3, *range(5, 10), *range(14, 19)]


def inputs(parts, bp, on, competition, spectral):
    prior = parts[:, :, 0]
    context = context_features(prior, bp, on, competition)
    # An attack by several players can reveal a quiet instrument under the tune.
    change = np.diff(prior, axis=0, prepend=prior[:1])
    ensemble = np.stack(
        [
            on.max(1),
            on.sum(1),
            np.maximum(change, 0).sum(1),
            np.maximum(-change, 0).sum(1),
        ],
        axis=-1,
    )
    return np.concatenate(
        (
            context,
            parts[:, :, 1:],
            spectral,
            np.broadcast_to(ensemble[:, None], (*prior.shape, 4)),
        ),
        axis=-1,
    ).astype(np.float32, copy=False)


class ArticulationNet(nn.Module):
    """Predict attacks independently of whether a pitch was already sounding."""

    def __init__(self):
        super().__init__()
        layers = [nn.BatchNorm2d(28), nn.Conv2d(28, 24, 1)]
        for i, dilation in enumerate((1, 2, 4, 1)):
            kernel = (5, 1) if i != 3 else (3, 3)
            layers.extend(
                [
                    nn.BatchNorm2d(24),
                    nn.SiLU(),
                    nn.Conv2d(
                        24,
                        24,
                        kernel,
                        padding=(dilation * (kernel[0] // 2), kernel[1] // 2),
                        dilation=(dilation, 1),
                    ),
                ]
            )
        self.net = nn.Sequential(
            *layers, nn.BatchNorm2d(24), nn.SiLU(), nn.Conv2d(24, 8, 1)
        )

    def forward(self, x):
        return self.net(x.permute(0, 3, 1, 2)).permute(0, 2, 3, 1)


def load(path=WEIGHTS):
    if not Path(path).is_file():
        raise ValueError(
            "Missing attack model. Train with python -m benchmarks.articulation using the research extra"
        )
    model = ArticulationNet()
    model.load_state_dict(load_file(str(path)))
    return model.eval()


def predict(model, x):
    return expit(_predict(model, x, context=15))


def peaks(prediction, prior, threshold=0.65):
    """Local attack maxima, also considering a second player entering at a held pitch."""
    from scipy.ndimage import maximum_filter1d

    # A strong percussive transient can light up many pitches at once. Require
    # pitch evidence in the following frames, allowing a slow instrumental attack.
    pooled = 0.5 * (prior + prediction[:, :, 0])
    support = maximum_filter1d(pooled, 7, axis=0, origin=-2)
    score = np.maximum(prediction[:, :, 3], prediction[:, :, 4]) * support**0.6
    return (
        (score >= threshold)
        & (score == maximum_filter1d(score, 9, axis=0))
        & (score > np.pad(score[:-1], ((1, 0), (0, 0))))
    )


def events(prediction, active, attacks, duration):
    """Turn accepted attacks into playable spans without requiring a gap for a repeat."""
    from scipy.ndimage import maximum_filter1d

    from .orchestral import PART_PITCHES, STEP, _event

    sustained = maximum_filter1d(active, 3, axis=0) >= 0.38
    result = []
    for j, pitch in enumerate(PART_PITCHES):
        starts = np.flatnonzero(attacks[:, j])
        if not len(starts):
            continue
        for start, end in zip(starts, np.r_[starts[1:], len(active)], strict=True):
            stop = min(start + 3, end)
            while stop < end and sustained[stop, j]:
                stop += 1
            if start * STEP < duration:
                confidence = (
                    max(prediction[start, j, 3:5])
                    if attacks.dtype == bool
                    else attacks[start, j]
                )
                result.append(_event(start, stop, pitch, confidence, duration))
    return sorted(result)


def combine(previous, prediction):
    """Retain the earlier activity detector as a stable prior for the voice decoder."""
    return 0.6 * previous + 0.4 * prediction[:, :, :3]
