"""P11: linear-symmetry structure discovery for linear task families.
Candidate hypothesis spaces, all built from the support maps, chosen by leave-one-task-out
few-shot validation on the support tasks:
  dense     no prior (min-norm least squares; the baseline)
  perm      canon/symmetry_v1 permutation-commutant space
  bicomm    double commutant: matrices commuting with every matrix that commutes with all support maps
            (symmetry_v1 with permutations replaced by arbitrary linear symmetries)
  span      span of the support maps (S09-style learned sharing subspace), rank by SVD gap
  union     per-task double commutants; each query picks the best-fitting one (mixture of charts)
Other families fall back to canon/symmetry_v1."""
import importlib.util, pathlib
import numpy as np
_s = importlib.util.spec_from_file_location("sym", pathlib.Path(__file__).resolve().parents[2] / "canon" / "symmetry_v1" / "method.py")
sym = importlib.util.module_from_spec(_s); _s.loader.exec_module(sym)
_cache = {}


def _null(M, gap=8.0, small=0.2):
    """Approximate null space of M. Cut the singular spectrum at the deepest point (largest null
    dimension) where consecutive singular values drop by more than `gap` and the part below is
    small relative to the top; exact zeros are found the same way (noise-free support)."""
    _, s, Vt = np.linalg.svd(M, full_matrices=True)
    s = np.r_[s, np.zeros(Vt.shape[0] - len(s))]; top = s[0]
    if top <= 1e-300:
        return Vt
    sf = np.maximum(s, 1e-13 * top)
    for i in range(len(s) - 1):  # i = index of last kept (non-null) singular value; scan from top
        if sf[i] / sf[i + 1] > gap and sf[i + 1] < small * top:
            return Vt[i + 1:]
    return Vt[:0]

def _comm_rows(T):  # rows r with r . vec(G) = vec(G T - T G), row-major vec
    n = T.shape[0]; I = np.eye(n)
    return np.kron(I, T.T) - np.kron(T, I)


def bicommutant(maps):
    n = maps[0].shape[0]
    sc = [T / (np.linalg.norm(T) + 1e-300) for T in maps]
    C = _null(np.concatenate([_comm_rows(T) for T in sc]))  # commutant basis
    if len(C) == 0:
        return np.eye(n * n).reshape(-1, n, n)
    return _null(np.concatenate([_comm_rows(G.reshape(n, n)) for G in C])).reshape(-1, n, n)


def span(maps, rel=1e-6):
    V = np.stack([T.ravel() for T in maps])
    _, s, Vt = np.linalg.svd(V, full_matrices=False)
    return Vt[s > rel * s[0]].reshape(-1, *maps[0].shape)


def perm_basis(maps, tol=1e-6):
    """symmetry_v1's space, computed as orbit-tied matrices (S13) instead of a kron null space:
    the canon version builds a (#perms*n^2, n^4) matrix and runs out of memory when many perms commute."""
    from itertools import permutations
    n = maps[0].shape[0]
    perms = np.array(list(permutations(range(n)))); keep = np.ones(len(perms), bool)
    for T in maps:
        s = np.abs(T).max() + 1e-300
        keep &= np.abs(T[perms[:, :, None], perms[:, None, :]] - T).max((1, 2)) < tol * s
    lab = np.arange(n * n)
    def root(a):
        while lab[a] != a: a = lab[a]
        return a
    for p in perms[keep]:
        for i in range(n):
            for j in range(n):
                a, b = root(i * n + j), root(p[i] * n + p[j])
                if a != b: lab[max(a, b)] = min(a, b)
    roots = np.array([root(a) for a in range(n * n)])
    return np.stack([(roots == r).astype(float).reshape(n, n) / np.sqrt((roots == r).sum()) for r in np.unique(roots)])


def fit(Bs, X, Y, lam=1e-9):
    if Bs is None:  # dense min-norm
        W = np.linalg.lstsq(X, Y, rcond=None)[0].T
        return W, 0.0
    F = np.stack([(X @ B.T).ravel() for B in Bs], 1)
    G = F.T @ F
    c = np.linalg.solve(G + (lam * np.trace(G) / len(Bs) + 1e-12) * np.eye(len(Bs)), F.T @ Y.ravel())
    r = Y.ravel() - F @ c
    dof = max(Y.size - np.linalg.matrix_rank(F), 1)
    return np.tensordot(c, Bs, 1), float(r @ r / dof / (Y.ravel() @ Y.ravel() + 1e-300))


def _maps(support):
    return [np.linalg.lstsq(Xs, Ys, rcond=None)[0].T for Xs, Ys in support]


def build(maps):
    """Return dict name -> predictor-builder (X, Y) -> W."""
    out = {"dense": lambda X, Y: fit(None, X, Y)[0]}
    B = bicommutant(maps); out["bicomm"] = lambda X, Y, B=B: fit(B, X, Y)[0]
    out["bicomm_ridge"] = lambda X, Y, B=B: fit(B, X, Y, lam=1e-2)[0]
    S = span(maps); out["span"] = lambda X, Y, S=S: fit(S, X, Y)[0]
    if maps[0].shape[0] <= 8:  # n! enumeration, as in the canon
        P = perm_basis(maps); out["perm"] = lambda X, Y, P=P: fit(P, X, Y)[0]
    bases, seen = [], []
    for T in maps:
        b = bicommutant([T])
        k = np.round(np.abs(b.reshape(len(b), -1).T @ b.reshape(len(b), -1)), 6).tobytes()
        if k not in seen:
            seen.append(k); bases.append(b)
    def uni(X, Y, bases=bases):
        fits = [fit(b, X, Y) for b in bases if len(b) < Y.size]
        return min(fits, key=lambda f: f[1])[0] if fits else fit(None, X, Y)[0]
    out["union"] = uni
    return out


def _nmse(W, Xt, Yt):
    P = Xt @ W.T
    return min(2.0, ((P - Yt) ** 2).mean() / (Yt.var() + 1e-12))


def select(support, n_train, reps=4, seed=0):
    maps = _maps(support); rng = np.random.default_rng(seed)
    errs = {}
    for i in range(len(support)):
        cands = build([maps[j] for j in range(len(support)) if j != i])
        Xs, Ys = support[i]
        for _ in range(reps):
            idx = rng.permutation(len(Xs)); tr, te = idx[:n_train], idx[n_train:]
            for name, f in cands.items():
                try:
                    e = _nmse(f(Xs[tr], Ys[tr]), Xs[te], Ys[te])
                except Exception:
                    e = 2.0
                errs.setdefault(name, []).append(e)
    score = {k: float(np.mean(v)) for k, v in errs.items()}
    best = min(score, key=lambda k: score[k])
    if score[best] > 0.8 * score["dense"]:  # a prior must earn its place on held-out support tasks
        best = "dense"
    return best, score, build(maps)


def solve(family, support, X, Y):
    if family != "filters":
        return sym.solve(family, support, X, Y)
    key = (support[0][0].tobytes(), len(X))
    if key not in _cache:
        _cache[key] = select(support, len(X))
    best, score, cands = _cache[key]
    W = cands[best](X, Y)
    return lambda Xq: Xq @ W.T
