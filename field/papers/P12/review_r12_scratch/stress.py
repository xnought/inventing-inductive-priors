"""r12 stress tests for P12 filters. Run from field/: uv run -q --with numpy --with scipy python papers/P12/review_r12_scratch/stress.py"""
import sys, time, importlib.util
from pathlib import Path
import numpy as np
F = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(F)); import tasks as T
def load(p, n):
    s = importlib.util.spec_from_file_location(n, p); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m
P12 = load(F / "papers/P12/method.py", "p12")
SYM = load(F / "canon/symmetry_v1/method.py", "sym")
def base(fam, sup, X, Y):
    W = np.linalg.lstsq(X, Y, rcond=None)[0]; return lambda Xq: Xq @ W
def score(solve, support, evals):
    return np.mean([T.error("filters", solve("filters", [(a.copy(), b.copy()) for a, b in support], X.copy(), Y.copy())(Xt), Yt) for X, Y, Xt, Yt in evals])
def orth(rng, n): return np.linalg.qr(rng.normal(size=(n, n)))[0]
def blockmask(n, b): 
    M = np.zeros((n, n))
    for k in range(0, n, b): M[k:k+b, k:k+b] = 1
    return M
def fam(name, rng, n=8):
    if name == "public_newQ":
        Q = np.eye(n)[rng.permutation(n)]; return lambda: Q.T @ T.circulant(n, {o: rng.normal() for o in (-1, 0, 1)}) @ Q
    if name == "rot_circulant":
        O = orth(rng, n); return lambda: O.T @ T.circulant(n, {o: rng.normal() for o in (-1, 0, 1)}) @ O
    if name == "circ_5tap":
        Q = np.eye(n)[rng.permutation(n)]; return lambda: Q.T @ T.circulant(n, {o: rng.normal() for o in (-2, -1, 0, 1, 2)}) @ Q
    if name == "full_circulant":  # 8 free coeffs, 8 supports
        return lambda: T.circulant(n, {o: rng.normal() for o in range(n)})
    if name.startswith("rotblock"):
        b = int(name[-1]); U, V = orth(rng, n), orth(rng, n); M = blockmask(n, b)
        return lambda: U @ (rng.normal(size=(n, n)) * M) @ V.T
    if name.startswith("permblock"):
        b = int(name[-1]); Q = np.eye(n)[rng.permutation(n)]; M = blockmask(n, b)
        return lambda: Q.T @ (rng.normal(size=(n, n)) * M) @ Q
    if name == "symmetric":
        def mk(): A = rng.normal(size=(n, n)); return (A + A.T) / 2
        return mk
    if name == "fixed_sparse":  # shared sparsity pattern, independent values
        M = rng.random((n, n)) < 0.25; return lambda: rng.normal(size=(n, n)) * M
    if name == "lowrank2":
        return lambda: rng.normal(size=(n, 2)) @ rng.normal(size=(2, n))
    # structureless
    if name == "dense": return lambda: rng.normal(size=(n, n))
    if name == "orthogonal": return lambda: orth(rng, n)
    if name == "fresh_sparse": return lambda: rng.normal(size=(n, n)) * (rng.random((n, n)) < 0.25)
    if name == "fresh_perm_scaled": return lambda: rng.normal() * np.eye(n)[rng.permutation(n)]
    raise KeyError(name)
def build(name, seed, n=8, n_support=8, n_train=2, n_sup=32, noise=0.0):
    rng = np.random.default_rng(seed); make = fam(name, rng, n)
    sup, ev = T._linear_tasks(make, n, rng, n_support, 12, n_train, n_sup_samples=n_sup)
    if noise:
        sup = [(a, b + noise * rng.normal(size=b.shape)) for a, b in sup]
        ev = [(X, Y + noise * rng.normal(size=Y.shape), Xt, Yt) for X, Y, Xt, Yt in ev]
    return sup, ev
def row(label, name, seeds=range(5), sym=True, **kw):
    r = {"P12": [], "sym": [], "base": []}; t0 = time.time()
    for s in seeds:
        sup, ev = build(name, s, **kw)
        r["P12"].append(score(P12.solve, sup, ev)); r["base"].append(score(base, sup, ev))
        if sym and kw.get("n", 8) == 8: SYM._cache.clear(); r["sym"].append(score(SYM.solve, sup, ev))
    f = lambda v: f"{np.mean(v):.4f}" if v else "  -   "
    print(f"{label:38s} P12 {f(r['P12'])}  sym {f(r['sym'])}  base {f(r['base'])}  ({time.time()-t0:.1f}s)", flush=True)
if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    if which in ("all", "struct"):
        print("== structured variants (n=8, 8 supports x 32, 2 train) ==")
        for nm in ["public_newQ", "rot_circulant", "circ_5tap", "full_circulant", "rotblock2", "rotblock4", "permblock2", "permblock4", "symmetric", "fixed_sparse", "lowrank2"]:
            row(nm, nm)
    if which in ("all", "null"):
        print("== structureless counterfactuals ==")
        for nm in ["dense", "orthogonal", "fresh_sparse", "fresh_perm_scaled"]:
            for ns in (2, 8, 16, 20, 64, 100):
                row(f"{nm} supports={ns}", nm, n_support=ns, sym=(ns <= 16))
        for nt in (1, 4, 8, 12):
            row(f"dense n_train={nt}", "dense", n_train=nt)
    if which in ("all", "robust"):
        print("== robustness ==")
        for nm in ["public_newQ", "rot_circulant", "rotblock2"]:
            for nz in (1e-9, 1e-6, 1e-3):
                row(f"{nm} noise={nz:g}", nm, noise=nz)
            row(f"{nm} sup_samples=6 (<n)", nm, n_sup=6)
            row(f"{nm} supports=2", nm, n_support=2)
            row(f"{nm} n_train=1", nm, n_train=1)
