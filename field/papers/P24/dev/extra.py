"""Extra filter checks: size, sparsity, timing (run from field root)."""
import sys, time, numpy as np
sys.path.insert(0, 'papers/P24/dev'); sys.argv = sys.argv[:1]
from stress import T, P24, P14, BASE, score
def fam(kind, g, n):
    if kind == 'perm':
        Q = np.eye(n)[g.permutation(n)]; return lambda: Q.T @ T.circulant(n, {o: g.normal() for o in (-1, 0, 1)}) @ Q
    if kind == 'sparse':   # per-task random sparsity (referee r12's family)
        return lambda: g.normal(size=(n, n)) * (g.random((n, n)) < 0.3)
    if kind == 'scaledperm':
        return lambda: np.eye(n)[g.permutation(n)] * g.normal(size=n)
    if kind == 'blocks2':  # P12's check: U D V^T, D 2x2-block diagonal
        U = np.linalg.qr(g.normal(size=(n, n)))[0]; V = np.linalg.qr(g.normal(size=(n, n)))[0]
        mask = np.kron(np.eye(n // 2), np.ones((2, 2)))
        return lambda: U @ (g.normal(size=(n, n)) * mask) @ V.T
for kind, n in [('perm', 16), ('perm', 32), ('sparse', 8), ('scaledperm', 8), ('blocks2', 8), ('blocks2', 32), ('perm', 128), ('sparse', 128)]:
    r = []; t0 = time.time()
    for sd in range(201, 204):
        g = np.random.default_rng(sd); S, E = T._linear_tasks(fam(kind, g, n), n, g, 8, 12, 2, n_sup_samples=max(32, 2 * n))
        P24._cache.clear(); t = time.time(); p = score(P24, 'filters', S, E); dt = time.time() - t
        r.append((score(BASE, 'filters', S, E), p, dt, P24._cache['last']))
    print(kind, n, 'base %.4f P24 %.4f  sec/seed %.1f' % (np.mean([a[0] for a in r]), np.mean([a[1] for a in r]), np.mean([a[2] for a in r])), r[-1][3], flush=True)
