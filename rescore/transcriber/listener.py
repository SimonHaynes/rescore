"""Independent dense onset proposal network using two spectral resolutions."""

from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file
from scipy.ndimage import maximum_filter1d
from scipy.special import expit
from torch import nn

WEIGHTS = Path("data/listener.safetensors")


def inputs(x, flux):
    """Use Basic Pitch, register and direct acoustics. Exclude fitted BSED outputs."""
    return np.concatenate((x[:, :, 1:4], x[:, :, 13:24], flux), axis=2)


class Listener(nn.Module):
    def __init__(self):
        super().__init__()
        layers = [nn.BatchNorm1d(28), nn.Conv1d(28, 32, 1)]
        for dilation in (1, 2, 4, 2, 1):
            layers.extend(
                [
                    nn.BatchNorm1d(32),
                    nn.SiLU(),
                    nn.Conv1d(32, 32, 3, dilation=dilation, padding=dilation),
                ]
            )
        self.layers = nn.Sequential(*layers, nn.SiLU(), nn.Conv1d(32, 3, 1))

    def forward(self, x):
        return self.layers(x.transpose(1, 2)).transpose(1, 2)


def load(path=WEIGHTS):
    net = Listener()
    net.load_state_dict(load_file(str(path)))
    return net.eval()


@torch.inference_mode()
def predict(net, x):
    frames = []
    for start in range(0, len(x), 384):
        a = max(0, start - 10)
        block = torch.from_numpy(x[a : start + 394].astype(np.float32)).transpose(0, 1)
        y = net(block).transpose(0, 1)[start - a : start - a + 384]
        frames.append(expit(y.numpy()))
    return np.concatenate(frames)


def strength(output):
    # Start probability and a sharper timing estimate, supported by activity.
    activity = maximum_filter1d(output[:, :, 2], 7, axis=0, origin=-2)
    return (0.65 * output[:, :, 0] + 0.35 * output[:, :, 1]) * activity**0.35


def peaks(scores, threshold):
    return (
        (scores >= threshold)
        & (scores == maximum_filter1d(scores, 7, axis=0))
        & (scores > np.pad(scores[:-1], ((1, 0), (0, 0))))
    )


def fuse(original, direct, extra, *, weight=0.42, cutoff=0.43):
    """Pool aligned peaks, allowing independent onsets to enter the final list.

    Use the original score at its chosen time and the new score at its own
    time, with a small tolerance for onset alignment differences.
    """
    old = maximum_filter1d(original, 5, axis=0)
    near = maximum_filter1d(direct, 5, axis=0)
    local = np.maximum(old, extra)
    scores = np.where(original > 0, (1 - weight) * original + weight * near, 0)
    fresh = np.where(extra > 0, (1 - weight) * local + weight * direct, 0)
    scores = np.maximum(scores, fresh)
    # Keep the timing of the better-supported reading, suppressing ties.
    selected = np.zeros_like(scores)
    t, j = np.nonzero(scores >= cutoff)
    busy = np.zeros_like(selected, dtype=bool)
    for i in np.argsort(-scores[t, j], kind="stable"):
        a, p = t[i], j[i]
        if not busy[a, p]:
            selected[a, p] = scores[a, p]
            busy[max(0, a - 3) : a + 4, p] = True
    return selected


def readings(model, window_net, x, flux):
    from .attack_window import score

    direct = strength(predict(model, inputs(x, flux)))
    t, j = np.nonzero(peaks(direct, 0.12))
    extra = np.zeros_like(direct)
    extra[t, j] = score([window_net], x, flux, t, j)[:, 3]
    return direct, extra
