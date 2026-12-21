"""Support spans, with independent fits on shared matrix blocks."""
import importlib.util
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

_spec = importlib.util.spec_from_file_location(
    "sym", Path(__file__).resolve().parents[2] / "canon/symmetry_v1/method.py")
sym = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(sym)


def _consistent(X, Y, W):
    return np.linalg.norm(X @ W - Y) <= 1e-8 * max(np.linalg.norm(Y), 1e-14)


def _span(maps, X, Y):
    # W is in row-vector convention, so Y = X W. Orthonormalize to
    # make the minimum-norm coefficient solution minimum Frobenius norm.
    s, p, q = maps.shape
    _, values, rows = np.linalg.svd(maps.reshape(s, -1), full_matrices=False)
    d = np.count_nonzero(values > 1e-9 * values[0])
    if d == s and d >= Y.size:
        return None  # a saturated sample span could interpolate by chance
    B = rows[:d].reshape(d, p, q)
    F = (X @ B).reshape(d, Y.size).T
    coef = np.linalg.lstsq(F, Y.ravel(), rcond=1e-9)[0]
    W = (coef @ rows[:d]).reshape(p, q)
    if _consistent(X, Y, W):
        return d, W


def _blocks(maps, X, Y):
    # A generic mixture preserves any common two-sided block structure.
    # Distinct nonzero singular values localize its vectors to blocks.
    weights = np.random.default_rng(0).normal(size=len(maps))
    U, _, Vt = np.linalg.svd(np.einsum('i,ijk->jk', weights, maps))
    local = U.T @ maps @ Vt.T
    strength = np.max(np.abs(local), axis=0)
    edges = strength > 1e-9 * strength.max()
    count, labels = connected_components(csr_matrix(edges), directed=False)
    if count == 1:
        return None
    W = np.zeros_like(local[0])
    dimension = 0
    A, C = X @ U, Y @ Vt.T
    for k in range(count):
        idx = np.flatnonzero(labels == k)
        block = np.ix_(idx, idx)
        part = local[:, idx][:, :, idx]
        if not edges[block].any():
            continue
        fit = _span(part, A[:, idx], C[:, idx])
        if fit is None:
            return None
        d, W[block] = fit
        dimension += d
    return dimension, U @ W @ Vt


def _ties(maps, X, Y):
    # Equal (or opposite) across-task signatures share a parameter.
    scale = np.abs(maps).max()
    if not scale:
        return None
    signatures = np.round(maps.reshape(len(maps), -1).T / scale, 9)
    signs = np.sign(signatures[np.arange(len(signatures)),
                               np.argmax(abs(signatures), axis=1)])
    active = np.flatnonzero(signs)
    _, group, sizes = np.unique(signatures[active] * signs[active, None],
                                axis=0, return_inverse=True, return_counts=True)
    d = len(sizes)
    if d > 4 * Y.size:
        return None  # bound design storage at fixed example count
    group = group.ravel()
    factors = signs[active] / np.sqrt(sizes[group])
    i, j = np.divmod(active, Y.shape[1])
    F = np.zeros((len(X), Y.shape[1], d))
    for f, x in zip(F, X):
        np.add.at(f, (j, group), x[i] * factors)
    coef = np.linalg.lstsq(F.reshape(Y.size, d), Y.ravel(), rcond=1e-9)[0]
    W = np.zeros_like(maps[0])
    W.flat[active] = factors * coef[group]
    return d, W


def _learn(support, X, Y):
    maps = []
    for A, C in support:
        W, _, rank, _ = np.linalg.lstsq(A, C, rcond=1e-9)
        if rank == A.shape[1] and _consistent(A, C, W):
            maps.append(W)
    if len(maps) >= 2:
        maps = np.stack(maps)
        fit = _span(maps, X, Y)
        if fit is not None:
            return fit[1]
        best = (X.shape[1] * Y.shape[1], None)
        for model in (_ties, _blocks):
            candidate = model(maps, X, Y)
            if candidate is not None:
                d, W = candidate
                if d < best[0] and _consistent(X, Y, W):
                    best = candidate
        if best[1] is not None:
            return best[1]
    return np.linalg.lstsq(X, Y, rcond=None)[0]


def solve(family, support, X, Y):
    if family != "filters":
        return sym.solve(family, support, X, Y)
    W = _learn(support, X, Y)
    return lambda Xq: Xq @ W
