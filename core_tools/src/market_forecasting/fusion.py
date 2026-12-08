"""Pure zero-intercept WLS helper recovered from the original fusion script."""
from __future__ import annotations

import numpy as np


def fit_zero_intercept_wls(X, y, w):
    XT_w_X = X.T @ (X * w[:, None])
    XT_w_y = X.T @ (w * y)
    return np.linalg.solve(XT_w_X, XT_w_y)