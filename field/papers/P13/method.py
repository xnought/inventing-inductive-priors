"""Choose a curve prior by replaying the training budget on support tasks."""
import importlib.util
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline

_spec = importlib.util.spec_from_file_location(
    "sym", Path(__file__).resolve().parents[2] / "canon/symmetry_v1/method.py")
sym = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(sym)


def _candidates(x, y, q):
    order = np.argsort(x)
    x, y = x[order], y[order]
    yield sym.solve("curves", [], x[:, None], y[:, None])(q[:, None]).ravel()

    # Linear tails, and a chord across every interior gap.
    slopes = np.diff(y) / np.diff(x)
    i = np.clip(x.searchsorted(q) - 1, 0, len(slopes) - 1)
    chord = y[i] + slopes[i] * (q - x[i])
    yield chord

    # A gap straddling one corner has a secant between the two
    # adjoining slopes. Intersect their continuations inside that gap.
    a = slopes[np.maximum(i - 1, 0)]
    b = slopes[np.minimum(i + 1, len(slopes) - 1)]
    left = y[i] + a * (q - x[i])
    right = y[i + 1] + b * (q - x[i + 1])
    corner = np.where(b > a, np.maximum(left, right), np.minimum(left, right))
    between = (slopes[i] - a) * (slopes[i] - b) < 0
    yield np.where(between, corner, chord)

    spline = CubicSpline(x, y, bc_type="natural")
    t = q.clip(x[0], x[-1])
    yield spline(t) + spline(t, 1) * (q - t)

    for length in (0.12, 0.35):
        def kernel(z):
            d = (z[:, None] - x) / (length * np.ptp(x))
            return np.exp(-0.5 * d**2)
        w = np.linalg.solve(kernel(x) + 1e-7 * np.eye(len(x)), y - y.mean())
        yield y.mean() + kernel(q) @ w


_last = None


def _select(support, n):
    global _last
    key = n, tuple((x.tobytes(), y.tobytes()) for x, y in support)
    if _last is None or key != _last[0]:
        rng = np.random.default_rng(42)
        errors = []
        for X, Y in support:
            x, y = X.ravel(), Y.ravel()
            for _ in range(16):
                order = rng.permutation(len(x))
                train, test = order[:n], order[n:]
                preds = np.stack(list(_candidates(x[train], y[train], x[test])))
                mse = np.mean((preds - y[test])**2, axis=1)
                errors.append(np.minimum(2, mse / (y[test].var() + 1e-12)))
        _last = key, np.argmin(np.mean(errors, axis=0))
    return _last[1]


def solve(family, support, X, Y):
    if family != "curves":
        return sym.solve(family, support, X, Y)
    choice = _select(support, len(X))

    def predict(Xq):
        for j, values in enumerate(_candidates(X.ravel(), Y.ravel(), Xq.ravel())):
            if j == choice:
                return values[:, None]
    return predict
