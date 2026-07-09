"""The baseline hierarchy (B0-B3), all sharing one identical ridge head.

Only the input feature blocks differ between models, so any performance gap is
attributable to the features, not the estimator.
"""

from __future__ import annotations

import numpy as np
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# Penalty grid searched *within each training fold* (RidgeCV uses efficient
# leave-one-out GCV). Tuning per fold is what stops a large, mostly-uninformative
# block (e.g. the 200-dim neural block) from degrading a model that already has
# strong features — the design doc's "nested CV for hyperparameters".
ALPHAS = np.logspace(-2.0, 5.0, 15)

# Single-block / concatenation models, each with its own per-fold ridge.
MODEL_BLOCKS: dict[str, list[str]] = {
    "B0": ["b0"],  # metadata / distribution prior
    "B1": ["b1"],  # Tribe's raw input embeddings
    "B2": ["b2"],  # Tribe neural features (the treatment)
    "B0+B1": ["b0", "b1"],  # the incremental-test baseline
}

# The headline incremental comparison from the design doc: B3 is the baseline
# (B0+B1) *stacked* with a second model in which the neural block explains the
# baseline's residual — i.e. the neural block's *partial* contribution.
BASE_BLOCKS = ["b0", "b1"]
ADD_BLOCKS = ["b2"]
HEADLINE_FULL = "B3"  # B0+B1 + (B2 on residual)
HEADLINE_BASE = "B0+B1"


def make_head() -> Pipeline:
    """Standardise-then-ridge with per-fold penalty selection (RidgeCV/GCV).

    Both the scaler and the ridge penalty are fit inside each training fold, so
    there is no leakage and every model is regularised appropriately for its own
    dimensionality — a fair, apples-to-apples comparison across B0-B3.
    """
    return Pipeline([("scale", StandardScaler()), ("ridge", RidgeCV(alphas=ALPHAS))])
