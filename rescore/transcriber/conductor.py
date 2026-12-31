"""Joint time, harmony and ensemble attack inference from offline audio."""

from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file
from scipy.ndimage import maximum_filter1d
from scipy.special import expit
from torch import nn

from . import listener, pretrained
from .networks import _predict

WEIGHTS = Path("data/conductor.safetensors")
CONTEXT = 38


def inputs(x, flux, maps=None):
    raw = listener.inputs(x, flux).astype(np.float32)
    if maps is None:
        return raw
    extra = pretrained.align(maps, len(x))
    # The soft tails carry information about competing notes and unisons.
    return np.concatenate([raw, np.log1p(100 * extra)], axis=-1)


class Block(nn.Module):
    """Temporal residual block with a second path for pitch interactions."""

    def __init__(self, c, dilation, interval):
        super().__init__()
        self.time = nn.Conv2d(
            c, c, (5, 1), padding=(2 * dilation, 0), dilation=(dilation, 1), groups=c
        )
        self.pitch = nn.Conv2d(
            c, c, (1, 3), padding=(0, interval), dilation=(1, interval), groups=c
        )
        self.project = nn.Sequential(
            nn.BatchNorm2d(c),
            nn.Conv2d(c, c * 2, 1),
            nn.SiLU(),
            nn.Dropout2d(0.08),
            nn.Conv2d(c * 2, c, 1),
        )
        self.scale = nn.Parameter(torch.full((1, c, 1, 1), 0.25))

    def forward(self, x):
        y = self.time(x)
        return x + self.scale * self.project(y + self.pitch(y))


class Conductor(nn.Module):
    """A shared soft attention pool lets quiet notes use louder players' timing."""

    def __init__(self, n_inputs=28, c=32):
        super().__init__()
        self.stem = nn.Sequential(
            nn.BatchNorm2d(n_inputs),
            nn.Conv2d(n_inputs, c, (5, 1), padding=(2, 0)),
            nn.BatchNorm2d(c),
            nn.SiLU(),
            nn.Conv2d(c, c, (3, 3), padding=1),
        )
        self.early = nn.Sequential(Block(c, 1, 12), Block(c, 2, 7), Block(c, 4, 1))
        self.mix = nn.Sequential(nn.BatchNorm2d(c), nn.Conv2d(c, 12, 1))
        self.pool = nn.Sequential(
            nn.Conv2d(8, 16, (5, 1), padding=(2, 0)),
            nn.SiLU(),
            nn.Conv2d(16, c, (5, 1), padding=(2, 0)),
        )
        self.late = nn.Sequential(Block(c, 4, 12), Block(c, 2, 1), Block(c, 1, 7))
        self.head = nn.Sequential(nn.BatchNorm2d(c), nn.SiLU(), nn.Conv2d(c, 7, 1))

    def forward(self, x):
        z = self.early(self.stem(x.permute(0, 3, 1, 2)))
        query, values = self.mix(z).split([4, 8], 1)
        weights = (query * 0.5).softmax(dim=-1).repeat_interleave(2, dim=1)
        pooled = (weights * values).sum(dim=-1, keepdim=True)
        z = self.late(z + self.pool(pooled))
        return self.head(z).permute(0, 2, 3, 1)


def save_state(net):
    return {k: v.detach().cpu().contiguous() for k, v in net.state_dict().items()}


def load_net(state):
    net = Conductor(len(state["stem.0.weight"]), len(state["stem.1.weight"]))
    net.load_state_dict(state)
    return net.eval().to(memory_format=torch.channels_last)


def load(path=WEIGHTS):
    if not Path(path).is_file():
        raise ValueError(
            f"Missing {path}. See CONDUCTOR.md for the CPU training instructions"
        )
    state = load_file(str(path))
    return [
        load_net(
            {k.split(".", 1)[1]: v for k, v in state.items() if k.startswith(f"{i}.")}
        )
        for i in range(int(state["count"]))
    ], float(state["threshold"])


def predict(models, x):
    # Ensemble probabilities rather than logits so an overconfident seed cannot dominate.
    return np.mean([expit(_predict(net, x, context=CONTEXT)) for net in models], axis=0)


def strength(y):
    activity = maximum_filter1d(y[:, :, 2], 7, axis=0, origin=-2)
    return (0.65 * y[:, :, 0] + 0.35 * y[:, :, 1]) * activity**0.25


def detect(y, threshold):
    score = strength(y)
    return score * listener.peaks(score, threshold)


def analyze(model, x, audio):
    """Use exactly the feature types and decision threshold packaged during training."""
    from .transients import transients

    nets, threshold = model
    maps = None
    if nets[0].stem[0].num_features == 34:
        maps = pretrained.cached_maps(audio)
    features = inputs(x, transients(audio), maps)
    return detect(predict(nets, features), threshold)
