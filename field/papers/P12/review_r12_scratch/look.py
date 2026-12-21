import sys, numpy as np
sys.path.insert(0, "papers/P12/review_r12_scratch"); import stress as S
T = S.T
# which branch fires on fresh_perm_scaled / fresh_sparse?
for nm, ns in [("fresh_perm_scaled", 8), ("fresh_sparse", 2), ("fresh_sparse", 8)]:
    sup, ev = S.build(nm, 0, n_support=ns)
    maps = np.stack([np.linalg.lstsq(a, b, rcond=None)[0] for a, b in sup])
    X, Y, Xt, Yt = ev[0]
    sp = S.P12._span(maps, X, Y); ti = S.P12._ties(maps, X, Y); bl = S.P12._blocks(maps, X, Y)
    print(nm, ns, "span", None if sp is None else sp[0], "ties d", None if ti is None else ti[0], "blocks", None if bl is None else bl[0],
          "common zeros", int((np.abs(maps).max(0) < 1e-9).sum()))
    errs = [T.error("filters", S.P12.solve("filters", sup, X, Y)(Xt), Yt) for X, Y, Xt, Yt in ev]
    print("   per-task P12 err", np.round(errs, 2))
# public generator, 30 seeds
e = []
for s in range(30):
    sup, ev = T.build("filters", seed=s)
    e.append(S.score(S.P12.solve, sup, ev))
print("public filters seeds 0-29 max err", max(e))
