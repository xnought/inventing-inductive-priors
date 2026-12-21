"""P22: recall by a learned alignment table (positions, not assumptions).

recall:  learn from the support tasks WHICH position holds the query and, for every position j the
         query can match, WHICH position holds the answer. Both are read off counts, the way IBM
         Model 2 (Brown et al. 1993, statistical machine translation) reads its alignment/distortion
         table a(i | j) off parallel text: here the alignment is observed exactly (token equality),
         so one counting pass is the whole EM. Prediction: sum the table rows of all positions that
         match the query and copy the token at the argmax position.
filters, curves: copied unchanged from papers/P14/method.py (support-validated prior selection,
         accepted round 1), which itself loads canon/symmetry_v1. No change of ours there.
"""
import importlib.util, pathlib
import numpy as np

_p = pathlib.Path(__file__).resolve().parents[2] / "canon" / "symmetry_v1" / "method.py"
_s = importlib.util.spec_from_file_location("sym_v1", _p)
sym = importlib.util.module_from_spec(_s); _s.loader.exec_module(sym)
_cache = {}

# ----------------------------------------------------------------------------- recall (new, P22)


def _match(rows, qp):
    """M[i, j] = 1/#matches if token j of row i equals the token at the query position qp."""
    M = (rows == rows[:, qp:qp + 1]).astype(float); M[:, qp] = 0
    return M / np.maximum(M.sum(1, keepdims=True), 1)


def _table(rows, ys, qp):
    """Alignment counts C[j, a]: rows whose query matches position j have their answer at position a."""
    A = (rows == ys[:, None]).astype(float)
    return _match(rows, qp).T @ (A / np.maximum(A.sum(1, keepdims=True), 1))


def _predict(rows, qp, C):
    S = _match(rows, qp) @ C
    S[:, qp] = -1  # never answer with the query itself
    return rows[np.arange(len(rows)), S.argmax(1)]


def _recall(support, X, Y):
    sup = [(Xs, Ys.reshape(-1)) for Xs, Ys in support if Xs.ndim == 2 and Xs.shape[1] == X.shape[1]]
    rows = np.concatenate([X] + [s[0] for s in sup]); ys = np.concatenate([Y.reshape(-1)] + [s[1] for s in sup])
    fits = [(qp, _table(rows, ys, qp)) for qp in range(rows.shape[1])]  # the query position is learned too
    acc = [(_predict(rows, qp, C) == ys).mean() for qp, C in fits]
    qp, C = fits[int(np.argmax(acc))]
    return lambda Xq: _predict(np.asarray(Xq), qp, C)


# ----------------------------------------------------------------------------- filters, curves
# Copied verbatim from papers/P14/method.py (round 1, accepted with fixes). Authors of P14 own it.

def _maps(support):
    return np.stack([np.linalg.lstsq(Xs, Ys, rcond=None)[0].T for Xs, Ys in support])


def _fit_subspace(B, X, Y, mean=None):
    """Least squares for W = mean + sum_b w_b B_b given Y = X W^T. B: (d, n, n). Min-norm if underdetermined."""
    R = Y - (X @ mean.T if mean is not None else 0)
    if len(B) == 0:
        W = np.zeros((Y.shape[1], X.shape[1]))
    else:
        F = np.stack([(X @ b.T).ravel() for b in B], 1)
        W = np.tensordot(np.linalg.lstsq(F, R.ravel(), rcond=None)[0], B, 1)
    return W + (mean if mean is not None else 0)


def _gauss_fit(mu, S, X, Y, lam):
    """Posterior mean of vec(W) under N(mu, S + lam I) given noiseless Y = X W^T (row-major vec)."""
    n_out, n_in = Y.shape[1], X.shape[1]
    A = np.kron(np.eye(n_out), X)                    # (N*n_out, n_out*n_in): A vec(W) = vec(Y)
    C = S + lam * np.eye(len(S))
    G = A @ C @ A.T + 1e-9 * np.trace(C) / len(C) * np.eye(len(A))
    w = mu + C @ A.T @ np.linalg.solve(G, Y.T.ravel() - A @ mu)
    return w.reshape(n_out, n_in)


def _candidates(maps, sym_basis):
    """Each candidate: (name, builder(maps_used) -> fit(X, Y) -> W)."""
    m, n, _ = maps.shape
    out = [("dense", lambda M: (lambda X, Y: _fit_subspace(np.eye(n * n).reshape(-1, n, n), X, Y)))]
    if sym_basis is not None and len(sym_basis) < n * n:
        out.append(("symmetry", lambda M: (lambda X, Y: _fit_subspace(sym_basis, X, Y))))
    for k in range(1, m - 1):
        def span(M, k=k):
            U = np.linalg.svd(M.reshape(len(M), -1), full_matrices=False)[2][:k]
            return lambda X, Y: _fit_subspace(U.reshape(-1, n, n), X, Y)
        out.append((f"span{k}", span))
    for r in range(1, n):
        def row(M, r=r):   # shared input (row) space: W = C V^T
            V = np.linalg.svd(np.concatenate(list(M), 0), full_matrices=False)[2][:r]
            B = np.einsum("ai,bj->abij", np.eye(n), V).reshape(-1, n, n)
            return lambda X, Y: _fit_subspace(B, X, Y)
        out.append((f"row{r}", row))
    for lam in (1e-3, 1e-2, 1e-1):
        def gauss(M, lam=lam):
            V = M.reshape(len(M), -1); mu = V.mean(0); S = np.cov(V.T, bias=True)
            l = lam * np.trace(S) / len(S) + 1e-12
            return lambda X, Y: _gauss_fit(mu, S, X, Y, l)
        out.append((f"gauss{lam:g}", gauss))
    return out


def _filters_select(support, N, rng):
    maps = _maps(support)
    try:
        sym._cache.clear()  # canon caches by support inputs only; recompute for these maps
        sb = sym._basis(support) if maps.shape[1] <= 8 else None
    except Exception:
        sb = None
    cands = _candidates(maps, sb)
    errs = np.zeros(len(cands))
    for i, (Xs, Ys) in enumerate(support):
        others = np.delete(maps, i, 0)
        fits = [b(others) for _, b in cands]
        for _ in range(6):
            idx = rng.permutation(len(Xs)); tr, te = idx[:N], idx[N:]
            for c, fit in enumerate(fits):
                W = fit(Xs[tr], Ys[tr]); Yt = Ys[te]
                errs[c] += min(2.0, ((Xs[te] @ W.T - Yt) ** 2).mean() / (Yt.var() + 1e-12))
    errs /= len(support) * 6
    best = int(np.argmin(errs))
    return cands[best][1](maps), cands[best][0], dict(zip([c[0] for c in cands], errs.round(4)))


def _filters(support, X, Y):
    key = ("f", support[0][0].tobytes(), support[0][1].tobytes(), len(X))
    if key not in _cache:
        _cache[key] = _filters_select(support, len(X), np.random.default_rng(0))
    fit, name, _ = _cache[key]
    W = fit(X, Y)
    return lambda Xq: Xq @ W.T


# ----------------------------------------------------------------------------- curves
def _design(x, knots, signs, lin):
    cols = [np.ones_like(x)] + ([x] if lin else [])
    cols += [np.maximum(s * (x - t), 0) for t, s in zip(knots, signs)]
    return np.stack(cols, -1)


def _batched_sse(x, y, K, Sg, lin):
    """K, Sg: (P, k) knot positions and signs. Returns sse (P,), weights (P, p)."""
    P = len(K)
    cols = [np.ones((P, len(x)))] + ([np.broadcast_to(x, (P, len(x)))] if lin else [])
    cols += [np.maximum(Sg[:, j:j + 1] * (x[None] - K[:, j:j + 1]), 0) for j in range(K.shape[1])]
    A = np.stack(cols, -1)                                   # (P, n, p)
    G = A.transpose(0, 2, 1) @ A + 1e-8 * np.eye(A.shape[2])
    w = np.linalg.solve(G, (A.transpose(0, 2, 1) @ y)[..., None])[..., 0]
    r = (A @ w[..., None])[..., 0] - y
    return (r ** 2).sum(1), w


def _fit_spline(x, y, k, lin, grid):
    if k == 0:
        A = _design(x, [], [], lin); w = np.linalg.lstsq(A, y, rcond=None)[0]
        return [], [], w
    signs = np.array([1.0, -1.0]) if not lin else np.array([1.0])   # with a linear term the sign is redundant
    best = None
    # exhaustive over the first one or two knots, greedy for the rest, then coordinate refinement
    if k >= 2:
        g = grid[::2]
        i, j = np.triu_indices(len(g), 1)
        Ks, Ss = [], []
        for s1 in signs:
            for s2 in signs:
                Ks.append(np.c_[g[i], g[j]]); Ss.append(np.tile([s1, s2], (len(i), 1)))
        K, Sg = np.concatenate(Ks), np.concatenate(Ss)
    else:
        K = np.repeat(grid, len(signs))[:, None]; Sg = np.tile(signs, len(grid))[:, None]
    sse, _ = _batched_sse(x, y, K, Sg, lin)
    b = int(np.argmin(sse)); knots, sg = list(K[b]), list(Sg[b])
    while len(knots) < k:
        Kc = np.array([knots + [t] for t in grid for s in signs]); Sc = np.array([sg + [s] for t in grid for s in signs])
        sse, _ = _batched_sse(x, y, Kc, Sc, lin); b = int(np.argmin(sse)); knots, sg = list(Kc[b]), list(Sc[b])
    h = grid[1] - grid[0]
    for it in range(4):   # coordinate passes: two on the grid, two on a 40x finer local grid
        for j in range(k):
            Kc, Sc = [], []
            for t in (grid if it < 2 else knots[j] + np.linspace(-h, h, 81)):
                for s in signs:
                    kk = list(knots); ss = list(sg); kk[j] = t; ss[j] = s; Kc.append(kk); Sc.append(ss)
            sse, _ = _batched_sse(x, y, np.array(Kc), np.array(Sc), lin)
            b = int(np.argmin(sse)); knots, sg = list(Kc[b]), list(Sc[b])
    _, w = _batched_sse(x, y, np.array([knots]), np.array([sg]), lin)
    return knots, sg, w[0]


def _spline_predict(model, lin):
    knots, sg, w = model
    return lambda xq: _design(xq, knots, sg, lin) @ w


_CURVE_LADDER = sorted([(k, lin) for k in range(5) for lin in (False, True)], key=lambda c: 2 * c[0] + c[1])


def _curves_select(support, N, rng, grid):
    errs = np.zeros(len(_CURVE_LADDER))
    reps = 3
    for Xs, Ys in support:
        x, y = Xs[:, 0], Ys[:, 0]
        for _ in range(reps):
            idx = rng.permutation(len(x)); tr, te = idx[:N], idx[N:]
            for c, (k, lin) in enumerate(_CURVE_LADDER):
                if k + 1 + lin > N - 1:
                    errs[c] += 2.0; continue
                f = _spline_predict(_fit_spline(x[tr], y[tr], k, lin, grid), lin)
                errs[c] += min(2.0, ((f(x[te]) - y[te]) ** 2).mean() / (y[te].var() + 1e-12))
    errs /= len(support) * reps
    # simplest model (fewest parameters; ladder is sorted that way) whose error is within 10% of the best
    pick = next(c for c in range(len(errs)) if errs[c] <= 1.1 * errs.min() + 1e-3)
    return _CURVE_LADDER[pick], dict(zip(map(str, _CURVE_LADDER), errs.round(4)))


def _curves(support, X, Y):
    xs = np.concatenate([s[0][:, 0] for s in support])
    grid = np.linspace(xs.min(), xs.max(), 81)
    key = ("c", support[0][0].tobytes(), support[0][1].tobytes(), len(X))
    if key not in _cache:
        _cache[key] = _curves_select(support, len(X), np.random.default_rng(0), grid)
    (k, lin), _ = _cache[key]
    f = _spline_predict(_fit_spline(X[:, 0], Y[:, 0], k, lin, grid), lin)
    return lambda Xq: f(Xq[:, 0])[:, None]


# ----------------------------------------------------------------------------- entry point
def solve(family, support, X, Y):
    if family == "recall" and X.ndim == 2:
        return _recall(support, X, Y)
    if family == "filters" and X.ndim == 2 and Y.ndim == 2:
        return _filters(support, X, Y)
    if family == "curves" and X.ndim == 2 and X.shape[1] == 1:
        return _curves(support, X, Y)
    return sym.solve(family, support, X, Y)
