"""Optional CPU models for orchestral analysis. Inputs are time x pitch x feature."""

from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file
from scipy.ndimage import uniform_filter1d
from scipy.special import expit
from torch import nn

DEFAULT_WEIGHTS = Path("data/orchestral.safetensors")


class Net(nn.Module):
    """Share filters across pitches and use a 13-frame temporal context."""

    def __init__(self, dim, nout=1):
        super().__init__()
        self.net = nn.Sequential(
            nn.BatchNorm2d(dim),
            nn.Dropout2d(0.13),
            nn.Conv2d(dim, 24, 1),
            nn.BatchNorm2d(24),
            nn.SiLU(),
            nn.Conv2d(24, 16, (5, 1), padding=(2, 0)),
            nn.BatchNorm2d(16),
            nn.SiLU(),
            nn.Conv2d(16, 16, (3, 3), padding=(4, 1), dilation=(4, 1)),
            nn.BatchNorm2d(16),
            nn.SiLU(),
            nn.Conv2d(16, nout, 1),
        )

    def forward(self, x):
        return self.net(x.permute(0, 3, 1, 2)).permute(0, 2, 3, 1)


def load_models(weights=DEFAULT_WEIGHTS):
    if not Path(weights).is_file():
        raise ValueError(
            f"Missing {weights}. Train with uv run --python 3.12 --extra research python -m benchmarks.train"
        )
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    state = load_file(str(weights), device="cpu")
    models = {"transition": state["transition"].numpy()}
    for name in ("melody0", "melody1", "melody2", "parts"):
        net = Net(63, 4 if name == "parts" else 1)
        prefix = name + "."
        net.load_state_dict(
            {k[len(prefix) :]: v for k, v in state.items() if k.startswith(prefix)}
        )
        models[name] = net.eval()
    return models


@torch.inference_mode()
def _predict(net, x, context=6):
    # Include the full receptive field so chunk boundaries are inaudible.
    blocks = []
    for start in range(0, len(x), 512):
        a, b = max(0, start - context), min(len(x), start + 512)
        block = torch.from_numpy(x[None, a : b + context])
        blocks.append(net(block)[0, start - a : b - a].numpy())
    return np.concatenate(blocks)


def part_probabilities(models, x):
    return uniform_filter1d(expit(_predict(models["parts"], x)), 3, axis=0)


def melody_logits(models, x):
    return np.mean(
        [_predict(models[f"melody{i}"], x)[:, :, 0] for i in range(3)], axis=0
    )


def context_features(cnn, bp, on, competition):
    """For each pitch, encode other active notes above, below and at the octave."""
    prev = np.maximum.accumulate(cnn, axis=1)
    nxt = np.maximum.accumulate(cnn[:, ::-1], axis=1)[:, ::-1]
    register = np.broadcast_to(
        np.linspace(-1, 1, cnn.shape[1], dtype=np.float32), cnn.shape
    )
    cols = [
        cnn,
        bp,
        on,
        register,
        np.pad(prev[:, :-1], ((0, 0), (1, 0))),
        np.pad(nxt[:, 1:], ((0, 0), (0, 1))),
        np.pad(cnn[:, :-12], ((0, 0), (12, 0))),
        np.pad(cnn[:, 12:], ((0, 0), (0, 12))),
    ]
    if competition is not None:
        cols.extend([np.sqrt(competition[:, :, 0]), competition[:, :, 1]])
    return np.stack(cols, axis=-1)


class VoiceNet(nn.Module):
    """Pitch activity, lowest pitch and interior pitches over a 25-frame window."""

    def __init__(self, channels=10):
        super().__init__()
        self.net = nn.Sequential(
            nn.BatchNorm2d(channels),
            nn.Conv2d(channels, 16, (5, 1), padding=(2, 0)),
            nn.BatchNorm2d(16),
            nn.SiLU(),
            nn.Conv2d(16, 16, (5, 1), padding=(4, 0), dilation=(2, 1)),
            nn.BatchNorm2d(16),
            nn.SiLU(),
            nn.Conv2d(16, 12, (5, 1), padding=(6, 0), dilation=(3, 1)),
            nn.BatchNorm2d(12),
            nn.SiLU(),
            nn.Conv2d(12, 3, 1),
        )

    def forward(self, x):
        return self.net(x.permute(0, 3, 1, 2)).permute(0, 2, 3, 1)


def voice_probabilities(net, x):
    return expit(_predict(net, x, context=12))
