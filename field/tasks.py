"""Task registry for the simulated field. numpy only.

A METHOD is a file `method.py` defining

    def solve(family, support, X, Y):
        '''family: str. support: list of (Xs, Ys) from OTHER tasks of the same family, with plenty
        of data: use them to discover the family's structure. (X, Y): the few training examples of
        the task to solve. Return a function predict(Xq) -> Yq.'''

Families (public versions; hidden held-out variants differ in ways not described here):
  filters   linear maps R^8 -> R^8 sharing a hidden structure. X (N, 8) float, Y (N, 8) float. N = 2.
  recall    token sequences [k1, v1, ..., kL, vL, q] (ints, opaque ids); Y = the value paired with q. N = 30.
  curves    1-D curves. X (N, 1) float, Y (N, 1) float. N = 12.
Score = mean error over evaluation tasks: normalized MSE for filters and curves (1.0 = predicting the
mean), error rate for recall. Lower is better. Time limit per family is enforced by the replicator.
"""
import numpy as np


def circulant(n, filt):
    W = np.zeros((n, n))
    for off, w in filt.items():
        for i in range(n):
            W[i, (i + off) % n] = w
    return W


def _filters(rng, variant="public", n=8):
    if variant == "public":
        Q = np.eye(n)[np.random.default_rng(11).permutation(n)]
        return lambda: Q.T @ circulant(n, {o: rng.normal() for o in (-1, 0, 1)}) @ Q, n
    raise KeyError(variant)


def _linear_tasks(make, n, rng, n_support, n_eval, n_train, n_sup_samples=32, n_test=200):
    def data(T, m):
        X = rng.normal(size=(m, n)); return X, X @ T.T
    support = [data(make(), n_sup_samples) for _ in range(n_support)]
    evals = []
    for _ in range(n_eval):
        T = make(); X, Y = data(T, n_train); Xt, Yt = data(T, n_test)
        evals.append((X, Y, Xt, Yt))
    return support, evals


def _recall_data(rng, m, L, K, U, kperm, vperm, swap=False):
    keys = np.stack([rng.permutation(K)[:L] for _ in range(m)]); vals = rng.integers(0, U, (m, L))
    qi = rng.integers(0, L, m); q = keys[np.arange(m), qi]; y = vals[np.arange(m), qi]
    kk, vv = kperm[keys], K + vperm[vals]  # opaque ids: keys in [0, K), values in [K, K + U)
    pairs = np.stack([vv, kk] if swap else [kk, vv], 2).reshape(m, 2 * L)
    return np.concatenate([pairs, kperm[q][:, None]], 1), K + vperm[y]


def _curves(rng, kinks=1):
    def make():
        ts = np.sort(rng.uniform(-1, 1, kinks)); a = rng.uniform(0.5, 2, kinks) * rng.choice([-1, 1], kinks)
        s = rng.choice([-1, 1], kinks); c = rng.uniform(-1, 1)
        return lambda x: sum(a[i] * np.maximum(s[i] * (x - ts[i]), 0) for i in range(kinks)) + c
    return make


def build(family, variant="public", seed=0, hidden=None):
    """Return (support, evals); evals = list of (X, Y, Xtest, Ytest)."""
    rng = np.random.default_rng(seed)
    if hidden is not None and variant != "public":
        return hidden(family, variant, rng)
    if family == "filters":
        make, n = _filters(rng)
        return _linear_tasks(make, n, rng, 8, 12, 2)
    if family == "recall":
        L, K, U = 4, 8, 8
        def task(m):
            return _recall_data(rng, m, L, K, U, rng.permutation(K), rng.permutation(U))
        support = [task(200) for _ in range(4)]
        evals = []
        for _ in range(6):
            kp, vp = rng.permutation(K), rng.permutation(U)
            X, Y = _recall_data(rng, 30, L, K, U, kp, vp); Xt, Yt = _recall_data(rng, 300, L, K, U, kp, vp)
            evals.append((X, Y, Xt, Yt))
        return support, evals
    if family == "curves":
        make = _curves(rng, 1)
        pts = lambda f, m: (lambda x: (x[:, None], f(x)[:, None]))(rng.uniform(-2, 2, m))
        support = [pts(make(), 64) for _ in range(8)]
        evals = []
        for _ in range(12):
            f = make(); X, Y = pts(f, 12); xt = np.linspace(-2, 2, 200)
            evals.append((X, Y, xt[:, None], f(xt)[:, None]))
        return support, evals
    raise KeyError(family)


def error(family, pred, Yt):
    pred = np.asarray(pred)
    if family == "recall":
        return float((pred.reshape(-1) != Yt.reshape(-1)).mean())
    pred = pred.reshape(Yt.shape)
    if not np.isfinite(pred).all():
        return 2.0
    return float(min(2.0, ((pred - Yt) ** 2).mean() / (Yt.var() + 1e-12)))


FAMILIES = ["filters", "recall", "curves"]
