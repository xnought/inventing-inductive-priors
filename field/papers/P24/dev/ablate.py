"""Ablations of P24 (run from field root): python papers/P24/dev/ablate.py
public = tasks.build(family, seed=1000..1002), the replicator's tasks; stress = dev/stress.py seeds 201-205."""
import sys, numpy as np
sys.path.insert(0, 'papers/P24/dev'); sys.argv = sys.argv[:1]
from stress import T, P24, build, score
orig = dict(OVERID=P24.OVERID, PRIORS=list(P24.PRIORS), _certified=P24._certified, _prior=P24._prior, _curves=P24._curves, _intertwined=P24._intertwined)

def reset():
    P24.OVERID = orig['OVERID']; P24.PRIORS[:] = orig['PRIORS']; P24._certified = orig['_certified']; P24._prior = orig['_prior']; P24._curves = orig['_curves']; P24._intertwined = orig['_intertwined']

def bicommutant(M):   # one-sided special case of the intertwiner prior: pairs restricted to P = Q
    n = M.shape[1]; I = np.eye(n)
    Z = P24._null([np.kron(I, T.T) - np.kron(T, I) for T in M], 2 * n * (M ** 2).sum())
    return P24._null([np.kron(z.reshape(n, n), I) - np.kron(I, z.reshape(n, n).T) for z in Z], 2 * n * len(Z))

def blocks2(g, n=8):
    U = np.linalg.qr(g.normal(size=(n, n)))[0]; V = np.linalg.qr(g.normal(size=(n, n)))[0]
    mask = np.kron(np.eye(n // 2), np.ones((2, 2))); return lambda: U @ (g.normal(size=(n, n)) * mask) @ V.T

import stress
_filt = stress.filt
stress.filt = lambda kind, g, n=8: blocks2(g, n) if kind == 'blocks2' else _filt(kind, g, n)

def fixed_curve(k, lin):
    def f(support, X, Y):
        xs = np.concatenate([s[0][:, 0] for s in support]); grid = np.linspace(xs.min(), xs.max(), 81)
        m = P24._fit_spline(X[:, 0], Y[:, 0], k, lin, grid)
        return lambda Xq: P24._sdesign(Xq[:, 0], m[0], m[1], lin) @ m[2]
    return f

def drop_unidentified(support, X, Y):   # data count as a selector: drop kinks the inputs cannot identify
    orig['_curves'](support, X, Y); key = P24._key("c", support)
    xs = np.concatenate([s[0][:, 0] for s in support]); grid = np.linspace(xs.min(), xs.max(), 81)
    x, y = X[:, 0], Y[:, 0]
    if not P24._cache[key]: return orig['_curves'](support, X, Y)
    k0, l0 = P24._cache[key][0]
    for k, lin in sorted([m for m in P24.MODELS if m[0] <= k0 and m[1] <= l0], key=lambda m: -P24._nparams(*m)):
        if P24._nparams(k, lin) > len(x): continue
        model = P24._fit_spline(x, y, k, lin, grid)
        if P24._jac_null(x, model, lin) == 0 or k == 0: break
    return lambda Xq: P24._sdesign(Xq[:, 0], model[0], model[1], lin) @ model[2]

def run(label, setup, cols):
    reset(); setup(); out = []
    for c in cols:
        vals = []
        for sd in ([1000, 1001, 1002] if c in ('filters', 'curves') else range(201, 206)):
            P24._cache.clear()
            if c in ('filters', 'curves'):
                S, E = T.build(c, 'public', sd); fam = c
            else:
                fam, S, E = build(c, sd)
            vals.append(score(P24, fam, S, E))
        out.append(f"{c} {np.mean(vals):.4f}")
    print(f"{label:45s} " + " | ".join(out), flush=True)

F = ['filters', 'circ8', 'diag', 'row2', 'blocks2', 'block44', 'dim7', 'dim8', 'dim9', 'col2', 'iid']
C = ['curves', 'c_k2', 'c_k3', 'c_k6', 'c_noise']
run('full P24', lambda: None, F + C)
run('- support certification (always span)', lambda: setattr(P24, '_certified', lambda k, M: k == 'span'), F)
run('- overidentification certificate', lambda: setattr(P24, 'OVERID', False), F)
run('- span prior', lambda: P24.PRIORS.remove('span'), F)
run('- intertwiner prior', lambda: P24.PRIORS.remove('intertwiner'), F)
run('intertwiner one-sided (P = Q, bicommutant)', lambda: setattr(P24, '_intertwined', bicommutant), F)
run('- curve certification: canon class k=1', lambda: setattr(P24, '_curves', fixed_curve(1, False)), C)
run('- curve certification: largest class k=4+lin', lambda: setattr(P24, '_curves', fixed_curve(4, True)), C)
run('data count as selector (drop unidentified kinks)', lambda: setattr(P24, '_curves', drop_unidentified), C)
