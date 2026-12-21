"""Ablation: P12 with only span, span+ties, span+blocks, full."""
import sys, numpy as np
sys.path.insert(0, "papers/P12/review_r12_scratch"); import stress as S
P = S.P12; ties0, blocks0 = P._ties, P._blocks
none = lambda *a: None
cfg = {"span only": (none, none), "span+ties": (ties0, none), "span+blocks": (none, blocks0), "full": (ties0, blocks0)}
cases = [("rot_circulant", {}), ("rotblock2", {}), ("permblock2", {}), ("permblock4", {}), ("symmetric", {}), ("fixed_sparse", {}),
         ("fresh_sparse", {"n_support": 2}), ("fresh_sparse", {"n_support": 8}), ("fresh_perm_scaled", {"n_support": 8}), ("fresh_perm_scaled", {"n_support": 64})]
print(f"{'case':34s}" + "".join(f"{c:>13s}" for c in cfg) + f"{'base':>9s}")
for nm, kw in cases:
    out = []
    for c, (t, b) in cfg.items():
        P._ties, P._blocks = t, b
        out.append(np.mean([S.score(P.solve, *S.build(nm, s, **kw)) for s in range(5)]))
    bs = np.mean([S.score(S.base, *S.build(nm, s, **kw)) for s in range(5)])
    print(f"{nm + ' ' + str(kw):34s}" + "".join(f"{v:13.4f}" for v in out) + f"{bs:9.4f}")
