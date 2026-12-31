"""A second onset detector that scores a short passage at alternate timings."""

from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file
from scipy.special import expit
from torch import nn

WEIGHTS = Path("data/attack_window.safetensors")
OFFSETS = np.arange(-3, 4)


def windows(x, transients, t, j):
    """21 acoustic frames per proposed pitch, excluding the first detector's scores."""
    idx = (t[:, None] + np.arange(-10, 11)).clip(0, len(x) - 1)
    return np.concatenate([x[idx, j[:, None]], transients[idx, j[:, None]]], axis=-1)


class WindowNet(nn.Module):
    def __init__(self):
        super().__init__()
        layers = [nn.BatchNorm1d(42), nn.Conv1d(42, 32, 1)]
        for dilation in (1, 2, 3, 1):
            layers.extend(
                [nn.BatchNorm1d(32), nn.SiLU(), nn.Conv1d(32, 32, 3, dilation=dilation)]
            )
        self.net = nn.Sequential(
            *layers, nn.BatchNorm1d(32), nn.SiLU(), nn.Conv1d(32, 2, 1)
        )

    def forward(self, x):
        return self.net(x.transpose(1, 2)).transpose(1, 2)


def load(path=WEIGHTS):
    model = WindowNet()
    model.load_state_dict(load_file(str(path)))
    return model.eval()


@torch.inference_mode()
def score(models, x, transients, t, j):
    if not len(t):
        return np.empty((0, 7))
    blocks = []
    for start in range(0, len(t), 512):
        s = slice(start, start + 512)
        data = torch.from_numpy(windows(x, transients, t[s], j[s]).astype(np.float32))
        blocks.append(
            np.mean([expit(net(data).numpy()[:, :, 0]) for net in models], axis=0)
        )
    return np.vstack(blocks)
