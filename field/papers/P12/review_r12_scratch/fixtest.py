"""Candidate fix for the ties harm: accept the ties expansion only if, leaving each support task out,
ties fitted from the other supports on N=2 of its rows predicts its remaining rows better than dense lstsq."""
import sys, numpy as np
sys.path.insert(0, "papers/P12/review_r12_scratch"); import stress as S
P = S.P12; ties0 = P._ties
def maps_of(sup):
    return np.stack([np.linalg.lstsq(a, b, rcond=None)[0] for a, b in sup])
def validated_ties(maps, X, Y, _ctx={}):
    sup = _ctx["sup"]; m = len(X); gain = []
    if len(maps) < 3: return None
    for k in range(len(maps)):
        rest = np.delete(maps, k, 0); a, b = sup[k]
        r = ties0(rest, a[:m], b[:m])
        if r is None: return None
        e_t = ((a[m:] @ r[1] - b[m:]) ** 2).mean()
        e_d = ((a[m:] @ np.linalg.lstsq(a[:m], b[:m], rcond=None)[0] - b[m:]) ** 2).mean()
        gain.append(e_t < e_d)
    return ties0(maps, X, Y) if np.mean(gain) > 0.5 else None
def solve(fam, sup, X, Y):
    validated_ties.__defaults__[0]["sup"] = sup; return P.solve(fam, sup, X, Y)
P._ties = validated_ties
for nm, kw in [("permblock4", {}), ("symmetric", {}), ("fixed_sparse", {}), ("permblock2", {}), ("public_newQ", {}),
               ("fresh_sparse", {"n_support": 2}), ("fresh_sparse", {"n_support": 8}), ("fresh_perm_scaled", {"n_support": 8}), ("dense", {})]:
    v = np.mean([S.score(solve, *S.build(nm, s, **kw)) for s in range(5)])
    print(f"{nm + ' ' + str(kw):34s} P12+validated ties {v:.4f}")
