"""Export portable, finite-feature boosted trees without serializing estimators."""

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

from rescore.transcriber.evidence import tree_scores


def fit(x, y, *, weights=None, iterations=75, leaves=12, seed=63):
    if not np.isfinite(x).all() or len(np.unique(y)) != 2:
        raise ValueError("Need finite evidence and both training classes")
    model = HistGradientBoostingClassifier(
        max_iter=iterations, learning_rate=.085, max_leaf_nodes=leaves,
        min_samples_leaf=25, l2_regularization=4, early_stopping=False,
        random_state=seed,
    ).fit(x, y, sample_weight=weights)
    trees = np.zeros((model.n_iter_, 2*leaves - 1, 5))
    for dest, (stage,) in zip(trees, model._predictors, strict=True):
        nodes = stage.nodes
        dest[:len(nodes)] = np.column_stack((
            np.where(nodes["is_leaf"], -1, nodes["feature_idx"].astype(int)),
            nodes["num_threshold"], nodes["left"], nodes["right"], nodes["value"],
        ))
    params = {"trees": trees, "intercept": model._baseline_prediction.ravel()[0]}
    test = x[::max(1,len(x)//256)]
    np.testing.assert_allclose(model.predict_proba(test)[:,1], tree_scores(test, params), atol=1e-6)
    return params
