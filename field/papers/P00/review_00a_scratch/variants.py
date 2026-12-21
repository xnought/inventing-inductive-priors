"""Reviewer r00a scratch: P00 vs canon on variant filter families built from tasks.py pieces."""
import sys, importlib.util, pathlib
import numpy as np
F = pathlib.Path(__file__).resolve().parents[3]
sys.path.insert(0, str(F)); import tasks as T
def load(p, n):
    s = importlib.util.spec_from_file_location(n, p); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m
M = {k: load(F / p / "method.py", k) for k, p in
     [("P00", "papers/P00"), ("sym", "canon/symmetry_v1"), ("base", "canon/baseline")]}

def fam(kind, rng, n=8):
    if kind == "public(perm seed 11)":
        Q = np.eye(n)[np.random.default_rng(11).permutation(n)]; offs = (-1, 0, 1)
    elif kind.startswith("perm seed"):
        Q = np.eye(n)[np.random.default_rng(int(kind.split()[-1])).permutation(n)]; offs = (-1, 0, 1)
    elif kind == "identity (plain circulant)":
        Q = np.eye(n); offs = (-1, 0, 1)
    elif kind == "seed-11 perm, 5 taps":
        Q = np.eye(n)[np.random.default_rng(11).permutation(n)]; offs = (-2, -1, 0, 1, 2)
    elif kind == "seed-11 perm, 2 taps (0,+1)":
        Q = np.eye(n)[np.random.default_rng(11).permutation(n)]; offs = (0, 1)
    elif kind == "structureless dense":
        return lambda: rng.normal(size=(n, n)) / np.sqrt(n), n
    elif kind == "structureless, seed-11 coords":
        return lambda: rng.normal(size=(n, n)) / np.sqrt(n), n
    return (lambda: Q.T @ T.circulant(n, {o: rng.normal() for o in offs}) @ Q), n

kinds = ["public(perm seed 11)", "perm seed 12", "perm seed 0", "perm seed 1003", "identity (plain circulant)",
         "seed-11 perm, 5 taps", "seed-11 perm, 2 taps (0,+1)", "structureless dense"]
for N in (2,):
  for kind in kinds:
    row = {k: [] for k in M}
    for seed in (2000, 2001, 2002):
        rng = np.random.default_rng(seed); make, n = fam(kind, rng)
        sup, ev = T._linear_tasks(make, n, rng, 8, 12, N); M["sym"]._cache.clear()  # sym caches basis by support[0] bytes; same rng seed across kinds would collide
        for k, m in M.items():
            row[k].append(np.mean([T.error("filters", m.solve("filters", sup, X, Y)(Xt), Yt) for X, Y, Xt, Yt in ev]))
    print(f"N={N} {kind:30s}", "  ".join(f"{k}={np.mean(v):.3f}" for k, v in row.items()))

# P00 ignores the support set: identical predictions with support replaced by garbage
rng = np.random.default_rng(5); make, n = fam("public(perm seed 11)", rng)
sup, ev = T._linear_tasks(make, n, rng, 8, 12, 2); X, Y, Xt, Yt = ev[0]
junk = [(rng.normal(size=a.shape), rng.normal(size=b.shape)) for a, b in sup]
print("P00 support-invariance max|diff| =", np.abs(M["P00"].solve("filters", sup, X, Y)(Xt) - M["P00"].solve("filters", junk, X, Y)(Xt)).max())
# N=1 claim
for k in ("P00", "sym"):
    e = [T.error("filters", M[k].solve("filters", sup, X[:1], Y[:1])(Xt), Yt) for X, Y, Xt, Yt in ev]
    print(f"N=1 public {k}: {np.mean(e):.4f}")
