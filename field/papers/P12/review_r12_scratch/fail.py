"""P12's named failure: target needs a direction the 8 supports never showed."""
import sys, numpy as np
sys.path.insert(0, "papers/P12/review_r12_scratch"); import stress as S
for k in (6, 8, 9, 12):
    r = []
    for seed in range(5):
        rng = np.random.default_rng(seed); n = 8; Bs = rng.normal(size=(k, n, n))
        make = lambda: np.tensordot(rng.normal(size=k), Bs, 1)
        sup, ev = S.T._linear_tasks(make, n, rng, 8, 12, 2)
        r.append((S.score(S.P12.solve, sup, ev), S.score(S.base, sup, ev)))
    r = np.mean(r, 0); print(f"span of {k} fixed dense matrices, 8 supports: P12 {r[0]:.4f} base {r[1]:.4f}")
