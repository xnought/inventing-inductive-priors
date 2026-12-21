"""Referee r23 stress tests. Run from field/: uv run -q --with numpy --with scipy python -m papers.P23.review_r23_scratch.stress [which]"""
import sys, time, numpy as np
import tasks as T
from papers.P23 import method as p23
from papers.P12 import method as p12
from papers.P13 import method as p13
from papers.P14 import method as p14
from canon.symmetry_v1 import method as sym
from canon.baseline import method as base
M = dict(P23=p23, P12=p12, P13=p13, P14=p14, sym=sym, base=base)

def lin(make, n, g, nsup=8, N=2, sig=0., sigs=None, nsamp=32):
    S, E = T._linear_tasks(make, n, g, nsup, 12, N, n_sup_samples=nsamp)
    sigs = sig if sigs is None else sigs
    S = [(x, y + sigs*g.standard_normal(y.shape)) for x, y in S]
    E = [(x, y + sig*g.standard_normal(y.shape), q, z) for x, y, q, z in E]
    return S, E

def filt_case(name, g, n=8):
    if name == 'circ_newQ':
        Q = np.eye(n)[g.permutation(n)]
        return lambda: Q.T @ T.circulant(n, {o: g.normal() for o in (-1, 0, 1)}) @ Q
    if name == 'circ5':
        return lambda: T.circulant(n, {o: g.normal() for o in (-2, -1, 0, 1, 2)})
    if name == 'dense':
        return lambda: g.normal(size=(n, n))
    if name == 'symm':
        def f():
            A = g.normal(size=(n, n)); return A + A.T
        return f
    if name == 'lowrank1':  # shared left/right: u v^T scaled
        U = g.normal(size=(n, 2)); V = g.normal(size=(n, 2))
        return lambda: U @ np.diag(g.normal(size=2)) @ V.T
    if name == 'sparse_rand':  # per-task random mask (structureless)
        return lambda: g.normal(size=(n, n)) * (g.random((n, n)) < .25)
    if name == 'scaledperm':
        return lambda: np.eye(n)[g.permutation(n)] * g.normal(size=n)
    if name == 'diag_rot':
        R = np.linalg.qr(g.normal(size=(n, n)))[0]
        return lambda: R @ np.diag(g.normal(size=n)) @ R.T
    raise KeyError

def run_filters(cases, seeds=range(4), **kw):
    for c in cases:
        for n in kw.pop('ns', [8]) if False else [kw.get('n', 8)]:
            res = {k: [] for k in M}; t = {k: 0. for k in M}
            for s in seeds:
                g = np.random.default_rng(500 + s)
                S, E = lin(filt_case(c, g, n), n, g, **{k: v for k, v in kw.items() if k != 'n'})
                for k, m in M.items():
                    t0 = time.time()
                    try:
                        res[k] += [T.error('filters', m.solve('filters', S, x, y)(q), z) for x, y, q, z in E]
                    except Exception as e:
                        res[k] += [np.nan]; print(k, 'ERR', type(e).__name__, str(e)[:80])
                    t[k] += time.time() - t0
            print(f"{c:12s} n={n} {kw}", ' '.join(f"{k}={np.mean(v):.4f}" for k, v in res.items()), flush=True)

def curve_fn(kind, g):
    if kind == 'quad':
        a, b, c = g.normal(size=3); return lambda x: a*x**2 + b*x + c
    if kind == 'sine':
        w, p = g.uniform(1, 3), g.uniform(0, 6); return lambda x: np.sin(w*x + p)
    if kind == 'abs2':  # two kinks, symmetric
        t = g.uniform(-1, 1); return lambda x: np.abs(x - t) + 0.5*np.abs(x + t)
    if kind == 'step':
        t = g.uniform(-1, 1); return lambda x: (x > t).astype(float)
    if kind == 'line':
        a, b = g.normal(size=2); return lambda x: a*x + b
    if kind == 'noise':  # structureless: iid values, smooth interpolation meaningless
        return None
    if kind.startswith('kinks'):
        return T._curves(g, int(kind[5:]))()
    raise KeyError

def run_curves(kinds, seeds=range(6), sig=0., sigs=None, N=12, lo=-2, hi=2, scale=1., dup=False):
    sigs = sig if sigs is None else sigs
    for kind in kinds:
        res = {k: [] for k in M if k != 'P12'}
        for s in seeds:
            g = np.random.default_rng(700 + s)
            def mk():
                f = curve_fn(kind, g)
                if f is None:
                    vals = g.normal(size=64)
                    return lambda x: np.interp(x, np.linspace(lo, hi, 64), vals)
                return lambda x: scale*f((x - lo)/(hi - lo)*4 - 2)
            def pts(f, m, sd):
                x = g.uniform(lo, hi, m)
                if dup: x[1::3] = x[0::3][:len(x[1::3])]
                return x[:, None], f(x)[:, None] + sd*g.standard_normal((m, 1))
            S = [pts(mk(), 64, sigs) for _ in range(8)]
            E = []
            for _ in range(12):
                f = mk(); x, y = pts(f, N, sig); xt = np.linspace(lo, hi, 200)[:, None]
                E.append((x, y, xt, f(xt)))
            for k in res:
                try:
                    res[k] += [T.error('curves', M[k].solve('curves', S, x, y)(q), z) for x, y, q, z in E]
                except Exception as e:
                    res[k] += [np.nan]; print(k, 'ERR', type(e).__name__, str(e)[:80])
        print(f"{kind:8s} sig={sig} sigs={sigs} N={N} x=[{lo},{hi}] scale={scale} dup={dup}", ' '.join(f"{k}={np.nanmean(v):.4f}" for k, v in res.items()), flush=True)

if __name__ == '__main__':
    w = sys.argv[1] if len(sys.argv) > 1 else 'all'
    if w in ('f', 'all'):
        run_filters(['circ_newQ', 'circ5', 'diag_rot', 'lowrank1', 'symm', 'dense', 'sparse_rand', 'scaledperm'])
        run_filters(['circ_newQ', 'circ5', 'diag_rot'], sig=.1)
        run_filters(['circ_newQ'], sig=.1, nsup=32)
        run_filters(['circ_newQ'], sig=.1, sigs=0.)
        run_filters(['circ_newQ'], sig=0., sigs=.1)
        run_filters(['circ_newQ'], sig=.1, nsup=2)
        run_filters(['circ_newQ', 'dense'], n=16)
        run_filters(['circ_newQ'], N=1)
    if w in ('c', 'all'):
        run_curves(['kinks1', 'kinks2', 'kinks4', 'quad', 'sine', 'abs2', 'step', 'line', 'noise'])
        run_curves(['kinks1', 'quad', 'sine', 'line', 'noise'], sig=.1)
        run_curves(['kinks1', 'kinks4'], lo=0, hi=100, scale=50.)
        run_curves(['kinks1'], dup=True)
        run_curves(['kinks1', 'kinks4'], N=6)
        run_curves(['kinks1', 'kinks4'], N=40)
        run_curves(['kinks1', 'kinks4'], sig=0., sigs=.1)
