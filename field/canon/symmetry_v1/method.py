"""Canon entry: the project's own results before the field started (Dec 20 2026).
filters: find every coordinate permutation that commutes with all support maps, fit inside the
         commuting subspace (compile.py).
recall:  match the query against the sequence and copy the neighbouring token (recall_assumptions.py),
         with the copy direction learned from the examples.
curves:  one ReLU unit, fit by scanning the kink position (neuron_search.py)."""
from itertools import permutations
import numpy as np
_cache = {}

def _basis(support):
    key = support[0][0].tobytes()
    if key not in _cache:
        maps = [np.linalg.lstsq(Xs, Ys, rcond=None)[0].T for Xs, Ys in support]
        n = maps[0].shape[0]
        perms = np.array(list(permutations(range(n)))); keep = np.ones(len(perms), bool)
        for T in maps:
            keep &= np.abs(T[perms[:, :, None], perms[:, None, :]] - T).max((1, 2)) < 1e-6
        rows = [np.kron(np.eye(n)[p], np.eye(n)) - np.kron(np.eye(n), np.eye(n)[p].T) for p in perms[keep]]
        _, s, Vt = np.linalg.svd(np.concatenate(rows), full_matrices=True)
        _cache[key] = Vt[int((s > 1e-9).sum()):].reshape(-1, n, n)
    return _cache[key]

def solve(family, support, X, Y):
    if family == "filters":
        Bs = _basis(support)
        F = np.stack([(X @ B.T).ravel() for B in Bs], 1)
        W = np.tensordot(np.linalg.lstsq(F, Y.ravel(), rcond=None)[0], Bs, 1)
        return lambda Xq: Xq @ W.T
    if family == "recall":
        def copy(Xq, d):
            out = np.empty(len(Xq), int)
            for i, row in enumerate(Xq):
                pos = np.flatnonzero(row[:-1] == row[-1])
                p = pos[0] + d if len(pos) else 1
                out[i] = row[min(max(p, 0), len(row) - 2)]
            return out
        d = max((1, -1), key=lambda d: (copy(X, d) == Y).mean())
        return lambda Xq: copy(Xq, d)
    best = None
    for t in np.linspace(-2, 2, 81):
        for s in (-1, 1):
            A = np.c_[np.maximum(s * (X[:, 0] - t), 0), np.ones(len(X))]
            w, res = np.linalg.lstsq(A, Y[:, 0], rcond=None)[:2]
            e = ((A @ w - Y[:, 0]) ** 2).sum()
            if best is None or e < best[0]:
                best = (e, t, s, w)
    _, t, s, w = best
    return lambda Xq: (np.c_[np.maximum(s * (Xq[:, 0] - t), 0), np.ones(len(Xq))] @ w)[:, None]
