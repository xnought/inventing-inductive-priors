"""Minimum energy inside a support-estimated residual ball."""
from pathlib import Path
import importlib.util
import numpy as np
from scipy.optimize import brentq

_spec = importlib.util.spec_from_file_location(
    "sym", Path(__file__).resolve().parents[2] / "canon/symmetry_v1/method.py")
sym = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(sym)


def fit(K, y, sigma, guard, allowance=2, reject_saturated=True):
    """Morozov discrepancy principle in kernel coordinates."""
    d, U = np.linalg.eigh(K)
    keep = d > np.finfo(float).eps * len(d) * d.max()
    d, U = d[keep], U[:, keep]
    z = U.T @ y
    radius = sigma * np.sqrt(len(y))
    tol = np.sqrt(np.finfo(float).eps) * np.linalg.norm(y)
    if guard and ((reject_saturated and len(d) == len(y)) or np.linalg.norm(y - U @ z) > max(allowance*radius, tol)):
        return None
    if radius >= np.linalg.norm(y) or not len(d):
        return np.zeros_like(y)

    def dual(t):
        return (1-t)*z / ((1-t)*d + t*d.max())

    def excess(t):
        return np.linalg.norm(y - U @ (d * dual(t))) - radius

    return U @ dual(0 if excess(0) >= -tol else brentq(excess, 0, 1))


def filters(support, X, Y, guard=True):
    # P12 span with P14's empirical second moment, in row convention.
    maps = np.stack([np.linalg.lstsq(a, b, rcond=None)[0] for a, b in support])
    noise = [np.sum((a @ w - b)**2) / ((len(a)-a.shape[1])*b.shape[1])
             for (a,b), w in zip(support, maps) if len(a)>a.shape[1]]
    F = (X @ maps).reshape(len(maps), -1)
    alpha = fit(F.T @ F, Y.ravel(), np.sqrt(np.mean(noise or [0])), guard)
    if alpha is None:
        return np.linalg.lstsq(X, Y, rcond=None)[0]
    return np.einsum('i,ijk->jk', F @ alpha, maps)


def contrasts(X, Y):
    i = X.ravel().argsort()
    gaps, dy = np.diff(X.ravel()[i]), np.diff(Y.ravel()[i])
    a, b = gaps[:-1], gaps[1:]
    scale = np.sqrt(a*a + b*b + (a+b)**2)
    ok = scale > 0
    return (a*dy[1:] - b*dy[:-1])[ok] / scale[ok]


def curves(support, X, Y):
    # P13 natural cubic in kernel form, with unpenalized affine trend.
    c = np.concatenate([contrasts(a,b) for a,b in support] + [np.array([])])
    sigma = np.median(abs(c)) / .67449 if len(c) else 0
    if np.ptp(X) == 0:
        return lambda q: np.full(q.shape, Y.mean())
    line = lambda q: np.c_[np.ones(len(q)), q]
    kernel = lambda q: abs(q - X.T)**3
    A, K = line(X), kernel(X)
    Q = np.linalg.qr(A, mode='complete')[0][:, 2:]
    alpha = np.zeros(len(X))
    if Q.size:
        alpha = Q @ fit(Q.T @ K @ Q, Q.T @ Y.ravel(), sigma, False)
    beta = np.linalg.lstsq(A, Y.ravel() - K @ alpha, rcond=None)[0]
    return lambda q: (kernel(q) @ alpha + line(q) @ beta)[:, None]


def solve(family, support, X, Y):
    if family == "recall":
        return sym.solve(family, support, X, Y)
    if family == "curves":
        return curves(support, X, Y)
    W = filters(support, X, Y)
    return lambda q: q @ W
