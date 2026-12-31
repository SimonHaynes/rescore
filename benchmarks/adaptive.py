"""Compare fixed, recording-specific and deliberately incorrect pitch guides."""

import json
import tempfile
from copy import deepcopy
from pathlib import Path

import numpy as np

from rescore.transcriber import adaptive, harmonics
from benchmarks.preprocess import _fixture
from benchmarks.separation import ROLES, si_sdr, synthesize


def main():
    sheet = _fixture()
    sheet["meter"] = 4
    wrong = deepcopy(sheet)
    for bar in wrong["bars"]:
        for note in bar["melody"]:
            note[2] += 1
    with tempfile.TemporaryDirectory() as temp:
        for keys in (("fl", "cl", "bn"), ("t1", "hn", "tu"), ("v1", "va", "vc")):
            stems = {
                role: synthesize(sheet, role, key, Path(temp))
                for role, key in zip(ROLES, keys, strict=True)
            }
            mix = sum(stems.values())
            for role in ROLES:
                target = stems[role]
                base = si_sdr(mix, target)
                row = {"players": keys, "role": role}
                for name, func, guide in [
                    ("fixed", harmonics.isolate, sheet),
                    ("adaptive", adaptive.isolate, sheet),
                    ("wrong_melody", adaptive.isolate, wrong),
                ]:
                    y = func(mix, guide, role)
                    row[name] = round(float(si_sdr(y, target) - base), 2)
                    assert np.isfinite(y).all()
                print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
