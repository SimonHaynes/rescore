"""Four folds grouped by work, restricted to the 21 development recordings."""

import json

import numpy as np
import torch
from scipy.optimize import minimize
from scipy.special import softmax
from sklearn.ensemble import HistGradientBoostingClassifier

from rescore.transcriber.networks import melody_logits
from rescore.transcriber.orchestral import PITCHES, contour
from rescore.transcriber.lead_sheet import _path
from benchmarks.train import _fit_melody, melody_data, transition_costs

FOLDS = (
    ("Beethoven-S3-",),
    ("Beethoven-S5-", "Beethoven-S7-"),
    ("Brahms-", "Beethoven-S9-"),
    ("Dvorak-",),
)


def linear(xs, targets):
    """MAP estimate of a shared pitch score with a Gaussian weight prior."""
    x = xs[targets > 0][::3].astype("float64")
    y = targets[targets > 0][::3] - 36
    std = x.std(axis=(0, 1)) + 0.01
    x = (x - x.mean(axis=(0, 1))) / std

    def cost(w):
        pred = softmax(x @ w, axis=1)
        loss = -np.log(pred[np.arange(len(y)), y] + 1e-14).sum()
        pred[np.arange(len(y)), y] -= 1
        grad = pred.reshape(-1) @ x.reshape(-1, len(w))
        return loss + 120 * (w @ w), grad + 240 * w

    return (
        minimize(
            cost,
            np.zeros(len(std)),
            jac=True,
            method="L-BFGS-B",
            options={"maxiter": 35},
        ).x
        / std
    )


def tree(xs, targets):
    """Use the 16 strongest acoustic candidates to sample hard negatives."""
    x = xs[::4]
    idx = np.argsort(-(x[:, :, 2] + x[:, :, 3]), axis=1)[:, :16]
    inputs = x[np.arange(len(x))[:, None], idx].reshape(-1, x.shape[-1])
    y = (PITCHES[idx] == targets[::4, None]).reshape(-1)
    return HistGradientBoostingClassifier(
        max_iter=85,
        l2_regularization=12,
        max_leaf_nodes=14,
        learning_rate=0.1,
        random_state=1,
        early_stopping=False,
    ).fit(inputs, y)


def compare(data, fold):
    train = [z for z in data if not z[2].startswith(fold)]
    xs = np.vstack([z[0] for z in train])
    targets = np.concatenate([z[1] for z in train])
    weights = linear(xs, targets)
    clf = tree(xs, targets)
    transition = transition_costs(train)
    models = {
        f"melody{i}": _fit_melody(train, seed).eval()
        for i, seed in enumerate((12, 23, 34))
    }
    for x, y, name in data:
        if not name.startswith(fold):
            continue
        cnn = melody_logits(models, x)
        methods = {
            "linear": x @ weights,
            "boosted_trees": clf.decision_function(x.reshape(-1, x.shape[-1])).reshape(
                x.shape[:2]
            ),
            "cnn": cnn,
        }
        preds = {key: PITCHES[z.argmax(axis=1)] for key, z in methods.items()}
        for key, z in methods.items():
            preds[key + "_interval"] = PITCHES[_path(z, transition * 0.35)]
        # Reconstruct the input grid for the production decoder's subsampling.
        n = np.zeros((2 * len(x), 109), np.float32)
        o = np.zeros_like(n)
        n[::2, PITCHES] = x[:, :, 2]
        o[::2, PITCHES] = x[:, :, 4]
        preds["orchestral"] = contour(cnn, transition, n, o)[0]
        yield {key: np.mean(p[y > 0] == y[y > 0]) for key, p in preds.items()}


def main():
    torch.set_num_threads(3)
    data = melody_data()
    if any(sum(name.startswith(f) for f in FOLDS) != 1 for _, _, name in data):
        raise ValueError("Each work must belong to exactly one validation fold")
    rows = [row for fold in FOLDS for row in compare(data, fold)]
    print(
        json.dumps(
            {
                "subset": "development",
                "count": len(rows),
                "pitch_43hz": {
                    k: round(100 * float(np.mean([r[k] for r in rows])), 2)
                    for k in rows[0]
                },
            }
        )
    )


if __name__ == "__main__":
    main()
