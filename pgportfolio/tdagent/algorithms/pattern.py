"""Shared pieces of the pattern-matching rules (BK, CORN-U, CORN-K).

Every expert looks for past windows of length ``w`` that resemble the latest
window, collects the price relatives that FOLLOWED those windows, and holds
the log-optimal constant portfolio on that sample.
"""
import logging

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy.optimize import minimize


def past_windows(data, w):
    """Windows ``data[i-w:i]`` for ``i = w..T-1`` (flattened, one per row), the
    relatives ``data[i]`` that followed each of them, and the latest window
    ``data[T-w:T]`` (flattened)."""
    T, N = data.shape
    windows = sliding_window_view(data, w, axis=0)          # (T-w+1, N, w)
    windows = windows.transpose(0, 2, 1).reshape(T - w + 1, w * N)
    return windows[:-1], data[w:], windows[-1]


def log_optimal_weights(X):
    """Weights on the simplex that maximise ``mean(log(X b))``."""
    n_assets = X.shape[1]
    x_0 = np.ones(n_assets) / n_assets

    def objective(b):
        return -np.mean(np.log(np.maximum(X.dot(b), 1e-12)))

    def gradient(b):
        return -np.mean(X / np.maximum(X.dot(b), 1e-12)[:, None], axis=0)

    res = minimize(objective, x_0, jac=gradient, bounds=[(0., 1.)] * n_assets,
                   constraints=({'type': 'eq', 'fun': lambda b: 1. - np.sum(b)},),
                   method='slsqp', options={'ftol': 1e-10, 'maxiter': 200})
    if not np.all(np.isfinite(res.x)):
        logging.warning('log-optimal portfolio not found; using uniform weights')
        return x_0
    b = np.clip(res.x, 0., 1.)
    return b / b.sum()
