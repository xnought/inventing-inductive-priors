"""P24: choose the prior by counting, not by rehearsal.

One rule for filters and curves, two counts (Count.lean).
1. Certification. A candidate prior is CERTIFIED if it contains every support task: for filters each
   support map lies in the prior built from the OTHER support maps (so the support has more maps than
   the prior has dimensions); for curves the model class fits every support curve. A filters prior is
   also certified if this task's own data identify AND OVERIDENTIFY it (rank = dim < number of observed
   outputs) and it
   fits them exactly (Sargan/Hansen overidentification test; the consistency gate of P12). Use the
   SMALLEST certified prior. Dense / the straight line is the fallback, so a structureless family gets the baseline.
2. Data count. Fit inside that prior by min-norm least squares: the directions the N training inputs
   identify (rank of the data map on the prior) are fitted, the rest stay at zero. null = dim - rank
   predicts which tasks will have error. No rehearsal and no held-back splits anywhere.

filters priors: span of support maps | intertwiner prior {W : P W = W Q for every pair (P, Q) with
                P T = T Q on all support maps T} (Schur's lemma; covers shared symmetries, shared input or
                output spaces, two-sided blocks) | dense (= baseline, always certified).
curves priors:  free-knot ReLU splines c + [m x] + sum_j a_j relu(s_j (x - t_j)), k = 0..4
                (fitter copied from papers/P14/method.py, Support-validated prior selection).
recall:         canon/symmetry_v1 unchanged.
"""
import importlib.util, pathlib, hashlib
import numpy as np

_p = pathlib.Path(__file__).resolve().parents[2] / "canon" / "symmetry_v1" / "method.py"
_s = importlib.util.spec_from_file_location("sym_v1", _p)
sym = importlib.util.module_from_spec(_s); _s.loader.exec_module(sym)
_cache = {}
TOL = 1e-6                     # relative residual below which a support task "lies in" a prior
PRIORS = ["span", "intertwiner"]   # dense is always present
OVERID = True                  # ablation switch: certification by the task's own surplus equations


def _key(tag, support):
    h = hashlib.sha1()
    for a, b in support:
        h.update(a.tobytes()); h.update(b.tobytes())
    return (tag, h.hexdigest())


def _orth(A, rel=1e-9):
    """Orthonormal basis (rows) of the row space of A."""
    if len(A) == 0:
        return A
    _, s, Vt = np.linalg.svd(A, full_matrices=False)
    return Vt[: int((s > rel * s[0]).sum())] if s[0] > 0 else Vt[:0]


# ----------------------------------------------------------------------------- filters
def _maps(support):
    return np.stack([np.linalg.lstsq(Xs, Ys, rcond=None)[0].T for Xs, Ys in support])   # y = W x


def _lstsq_basis(B, X, Y):
    """Min-norm fit of W = sum_j c_j B_j (B orthonormal rows over vec(W)) to Y = X W^T; returns W and rank."""
    n = X.shape[1]
    if len(B) == 0:
        return np.zeros((n, n)), 0
    A = np.stack([(X @ b.reshape(n, n).T).ravel() for b in B], 1)        # data map restricted to the prior
    c, _, rank, _ = np.linalg.lstsq(A, Y.ravel(), rcond=1e-9)
    return (c @ B).reshape(n, n), rank


def _null(Ks, scale):
    """Orthonormal basis (rows) of the common null space of the matrices Ks, via the Gram matrix."""
    G = sum(K.T @ K for K in Ks)
    w, V = np.linalg.eigh(G)
    return V[:, w <= 1e-12 * scale].T


def _intertwined(M):
    """Pairs (P, Q) with P T = T Q for every support map T (Schur: the maps' symmetries), then every W
    with P W = W Q for all those pairs. Row-major vec: vec(A X B) = (A kron B^T) vec(X)."""
    n = M.shape[1]; I = np.eye(n)
    PQ = _null([np.hstack([np.kron(I, T.T), -np.kron(T, I)]) for T in M], 2 * n * (M ** 2).sum())
    return _null([np.kron(pq[:n * n].reshape(n, n), I) - np.kron(I, pq[n * n:].reshape(n, n).T) for pq in PQ],
                 2 * n * len(PQ))                       # each pair (P, Q) has unit norm


def _prior(kind, M):
    """A linear prior built from support maps M (m, n, n): (dim, project(W) -> W, fit(X, Y) -> (W, rank))."""
    m, n, _ = M.shape
    if kind == "dense":                                 # the baseline: min-norm dense least squares
        def fit(X, Y):
            W, _, r, _ = np.linalg.lstsq(X, Y, rcond=1e-9); return W.T, r * n
        return n * n, (lambda W: W), fit
    if kind == "span":
        B = _orth(M.reshape(m, -1))
    elif kind == "intertwiner":
        if n > 32:
            return None                                 # compute limit: 2n^2 x 2n^2 eigenproblem
        B = _intertwined(M)
    else:
        raise KeyError(kind)
    return len(B), (lambda W: ((B @ W.ravel()) @ B).reshape(n, n)), (lambda X, Y: _lstsq_basis(B, X, Y))


def _certified(kind, M):
    """Support count: every support map lies in the prior built from the OTHER support maps."""
    for i in range(len(M)):
        pr = _prior(kind, np.delete(M, i, 0))
        if pr is None or np.linalg.norm(M[i] - pr[1](M[i])) > TOL * (np.linalg.norm(M[i]) + 1e-12):
            return False
    return True


def _filters(support, X, Y):
    key = _key("f", support)
    if key not in _cache:
        M = _maps(support)
        _cache[key] = [(k, _prior(k, M), k == "dense" or _certified(k, M)) for k in ["dense"] + PRIORS]
    best = None
    for name, pr, by_support in _cache[key]:
        if pr is None:
            continue
        dim, _, fit = pr
        W, rank = fit(X, Y)                             # data count: min-norm, unidentified directions stay 0
        # overidentified (rank < number of observed numbers) and fitted exactly: the task's own data certify
        by_data = OVERID and rank == dim < Y.size and np.linalg.norm(X @ W.T - Y) <= TOL * (np.linalg.norm(Y) + 1e-12)
        if (by_support or by_data) and (best is None or dim < best[0]):
            best = (dim, name, W, rank, by_support)
    dim, name, W, rank, by_support = best
    _cache["last"] = (name, (dim - rank, dim, "support" if by_support else "data"))
    return lambda Xq: Xq @ W.T


# ----------------------------------------------------------------------------- curves
# spline fitter copied from papers/P14/method.py (P14, accepted round 1), unchanged
def _sdesign(x, knots, signs, lin):
    cols = [np.ones_like(x)] + ([x] if lin else [])
    cols += [np.maximum(s * (x - t), 0) for t, s in zip(knots, signs)]
    return np.stack(cols, -1)


def _batched_sse(x, y, K, Sg, lin):
    P = len(K)
    cols = [np.ones((P, len(x)))] + ([np.broadcast_to(x, (P, len(x)))] if lin else [])
    cols += [np.maximum(Sg[:, j:j + 1] * (x[None] - K[:, j:j + 1]), 0) for j in range(K.shape[1])]
    A = np.stack(cols, -1)
    G = A.transpose(0, 2, 1) @ A + 1e-8 * np.eye(A.shape[2])
    w = np.linalg.solve(G, (A.transpose(0, 2, 1) @ y)[..., None])[..., 0]
    r = (A @ w[..., None])[..., 0] - y
    return (r ** 2).sum(1), w


def _fit_spline(x, y, k, lin, grid):
    if k == 0:
        A = _sdesign(x, [], [], lin); w = np.linalg.lstsq(A, y, rcond=None)[0]
        return [], [], w
    signs = np.array([1.0, -1.0]) if not lin else np.array([1.0])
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
    for it in range(4):
        for j in range(k):
            Kc, Sc = [], []
            for t in (grid if it < 2 else knots[j] + np.linspace(-h, h, 81)):
                for s in signs:
                    kk = list(knots); ss = list(sg); kk[j] = t; ss[j] = s; Kc.append(kk); Sc.append(ss)
            sse, _ = _batched_sse(x, y, np.array(Kc), np.array(Sc), lin)
            b = int(np.argmin(sse)); knots, sg = list(Kc[b]), list(Sc[b])
    _, w = _batched_sse(x, y, np.array([knots]), np.array([sg]), lin)
    return knots, sg, w[0]


MODELS = sorted([(k, lin) for k in range(5) for lin in (False, True)], key=lambda c: 2 * c[0] + c[1])
CURVE_TOL = 1e-3               # relative support residual that counts as "fits" (the knot-grid fitter is approximate)


def _nparams(k, lin):
    return 1 + lin + 2 * k


def _jac_null(x, model, lin):
    """Unidentified directions of the fitted spline at the inputs x: p - rank(Jacobian)."""
    knots, sg, w = model
    cols = [np.ones_like(x)] + ([x] if lin else [])
    for j, (t, s) in enumerate(zip(knots, sg)):
        a = w[1 + lin + j]
        cols += [np.maximum(s * (x - t), 0), -a * s * (s * (x - t) > 0)]
    J = np.stack(cols, 1)
    return J.shape[1] - np.linalg.matrix_rank(J, tol=1e-8 * max(np.abs(J).max(), 1e-300))


def _curves(support, X, Y):
    xs = np.concatenate([s[0][:, 0] for s in support])
    grid = np.linspace(xs.min(), xs.max(), 81)
    key = _key("c", support)
    if key not in _cache:   # support count: worst relative residual of each model class on the support curves
        res = []
        for k, lin in MODELS:
            r = 0.0
            for Xs, Ys in support:
                x, y = Xs[:, 0], Ys[:, 0]
                kn, sg, w = _fit_spline(x, y, k, lin, grid)
                r = max(r, ((_sdesign(x, kn, sg, lin) @ w - y) ** 2).mean() / (y.var() + 1e-12))
            res.append(r)
        res = np.array(res)
        _cache[key] = [MODELS[i] for i in range(len(MODELS)) if res[i] <= CURVE_TOL]
    x, y = X[:, 0], Y[:, 0]
    if not _cache[key]:                                   # no certified prior: baseline straight line
        _cache["last"] = ((0, True), None)
        model = _fit_spline(x, y, 0, True, grid); lin = True
        return lambda Xq: _sdesign(Xq[:, 0], model[0], model[1], lin) @ model[2]
    k, lin = _cache[key][0]                               # support count: smallest certified model
    model = _fit_spline(x, y, k, lin, grid)               # P14's fit (1e-8 ridge picks the small-slope solution
    _cache["last"] = ((k, lin), (_jac_null(x, model, lin), _nparams(k, lin)))   # along unidentified directions)
    return lambda Xq: _sdesign(Xq[:, 0], model[0], model[1], lin) @ model[2]


# ----------------------------------------------------------------------------- entry point
def solve(family, support, X, Y):
    if family == "filters" and X.ndim == 2 and Y.ndim == 2:
        return _filters(support, X, Y)
    if family == "curves" and X.ndim == 2 and X.shape[1] == 1:
        f = _curves(support, X, Y)
        return lambda Xq: f(Xq)[:, None]
    return sym.solve(family, support, X, Y)
