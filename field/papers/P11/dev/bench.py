"""Self-made linear families (NOT the hidden ones) to test structure discovery. Run from field/."""
import sys, time, importlib.util, numpy as np
sys.path.insert(0, "."); import tasks as T
def load(p, n):
    s = importlib.util.spec_from_file_location(n, p); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m
P11 = load("papers/P11/method.py", "p11"); SYM = load("canon/symmetry_v1/method.py", "s"); BASE = load("canon/baseline/method.py", "b")
n = 8
def fams(rng):
    Q = np.linalg.qr(rng.normal(size=(n, n)))[0]; Pm = [np.eye(n)[rng.permutation(n)] for _ in range(2)]
    A = rng.normal(size=(n, n)) / 3; U = rng.normal(size=(n, 2)); V = rng.normal(size=(n, 2)); M0 = rng.normal(size=(n, n))
    L = np.eye(n, k=-1); Up = np.eye(n, k=1); one = np.ones((n, n))
    c3 = lambda: T.circulant(n, {o: rng.normal() for o in (-1, 0, 1)})
    return {
     "perm_circ3": lambda: Pm[0].T @ c3() @ Pm[0],
     "orth_circ3": lambda: Q.T @ c3() @ Q,
     "mix2charts": lambda: (lambda P: P.T @ c3() @ P)(Pm[rng.integers(2)]),
     "poly_A": lambda: sum(rng.normal() * np.linalg.matrix_power(A, k) for k in range(3)),
     "deepsets": lambda: rng.normal() * np.eye(n) + rng.normal() * one,
     "toeplitz_open": lambda: rng.normal() * np.eye(n) + rng.normal() * L + rng.normal() * Up,
     "circ8_perm": lambda: Pm[1].T @ T.circulant(n, {o: rng.normal() for o in range(8)}) @ Pm[1],
     "lowrank_shared": lambda: U @ rng.normal(size=(2, 2)) @ V.T,
     "circ_plus_fixed": lambda: c3() + M0,
     "orth_circ_plus_sym": lambda: Q.T @ c3() @ Q + rng.normal() * one,
     "orth_circ8": lambda: Q.T @ T.circulant(n, {o: rng.normal() for o in range(8)}) @ Q,
     "orth_block2": lambda: Q.T @ np.kron(np.eye(4), np.ones((2, 2))) * 0 + Q.T @ __import__("scipy.linalg").linalg.block_diag(*[rng.normal(size=(2, 2)) for _ in range(4)]) @ Q,
     "orth_block4": lambda: Q.T @ __import__("scipy.linalg").linalg.block_diag(*[rng.normal(size=(4, 4)) for _ in range(2)]) @ Q,
     "rank1_random": lambda: np.outer(rng.normal(size=n), rng.normal(size=n)),
     "random_orth": lambda: np.linalg.qr(rng.normal(size=(n, n)))[0],
     "random_dense": lambda: rng.normal(size=(n, n)),
    }
def run(fam, seed, noise=0.0):
    rng = np.random.default_rng(seed); make = fams(rng)[fam]
    sup, ev = T._linear_tasks(make, n, rng, 8, 12, 2)
    if noise: sup = [(a, b + noise * rng.normal(size=b.shape)) for a, b in sup]
    out = {}
    for nm, m in (("base", BASE), ("sym", SYM), ("p11", P11)):
        if nm == "sym" and fam in ("deepsets",): out[nm] = float("nan"); continue  # canon OOMs here
        m._cache.clear() if hasattr(m, "_cache") else None
        out[nm] = np.mean([T.error("filters", m.solve("filters", sup, X, Y)(Xt), Yt) for X, Y, Xt, Yt in ev])
    out["pick"] = P11._cache[(sup[0][0].tobytes(), 2)][0]
    return out
if __name__ == "__main__":
    noise = float(sys.argv[1]) if len(sys.argv) > 1 else 0.0
    names = sys.argv[2:] or list(fams(np.random.default_rng(0)))
    for f in names:
        rs = [run(f, s, noise) for s in range(3)]
        print(f"{f:20s} base {np.mean([r['base'] for r in rs]):.3f}  sym {np.mean([r['sym'] for r in rs]):.3f}  p11 {np.mean([r['p11'] for r in rs]):.3f}  picks {[r['pick'] for r in rs]}", flush=True)
