"""Ablation: P11 with vs without the bicommutant candidates, at 8 and 4 support tasks. Run from field/."""
import sys; sys.path.insert(0, "papers/P11/dev"); sys.argv = ["x"]
import numpy as np, bench as B
P = B.P11
def run(fam, seed, nsup, noise, drop):
    rng = np.random.default_rng(seed); make = B.fams(rng)[fam]
    sup, ev = B.T._linear_tasks(make, 8, rng, nsup, 12, 2)
    if noise: sup = [(a, b + noise * rng.normal(size=b.shape)) for a, b in sup]
    orig = P.build
    def build(maps):
        c = orig(maps)
        return {k: v for k, v in c.items() if not any(k.startswith(d) for d in drop)}
    P.build = build; P._cache.clear()
    e = np.mean([B.T.error("filters", P.solve("filters", sup, X, Y)(Xt), Yt) for X, Y, Xt, Yt in ev])
    P.build = orig; return e
for fam in ["orth_circ8", "circ8_perm", "orth_block2", "orth_block4", "deepsets", "orth_circ3", "random_dense"]:
    for nsup in (8, 4):
        r = [np.mean([run(fam, s, nsup, nz, d) for s in range(3)]) for nz in (0, 0.1) for d in ((), ("bicomm", "union"))]
        print(f"{fam:14s} sup={nsup}  noise0: full {r[0]:.3f} no-bicomm {r[1]:.3f} | noise0.1: full {r[2]:.3f} no-bicomm {r[3]:.3f}", flush=True)
