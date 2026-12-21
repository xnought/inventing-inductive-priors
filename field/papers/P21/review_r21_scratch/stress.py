"""Referee r21 stress tests for P21. Run from field/:
uv run -q --with numpy --with scipy python -m papers.P21.review_r21_scratch.stress"""
import numpy as np, time, warnings
import tasks as T
from papers.P21 import method as m
from canon.baseline import method as base
from canon.symmetry_v1 import method as sym

def score(f, data, solve):
    out = []
    for s, e in data:
        out.append(np.mean([T.error(f, solve(f, s, x, y)(q), z) for x, y, q, z in e]))
    return float(np.mean(out))

def filt(seed, n=8, kind='circ', perm_seed=None, n_sup=8, n_train=2, sig_s=0., sig_t=0., n_sup_samples=32):
    g = np.random.default_rng(seed)
    P = np.eye(n)[np.random.default_rng(perm_seed if perm_seed is not None else 1000+seed).permutation(n)]
    if kind == 'circ':
        make = lambda: P.T @ T.circulant(n, {o: g.normal() for o in (-1, 0, 1)}) @ P
    elif kind == 'circ5':
        make = lambda: P.T @ T.circulant(n, {o: g.normal() for o in (-2,-1, 0, 1,2)}) @ P
    elif kind == 'iid':
        make = lambda: g.normal(size=(n, n))
    elif kind == 'sym':   # symmetric matrices: structure not a small span (dim n(n+1)/2)
        def make():
            A = g.normal(size=(n, n)); return (A + A.T) / 2
    elif kind == 'diag':   # diagonal in a fixed hidden basis (n-dim span)
        Qb = np.linalg.qr(np.random.default_rng(5).normal(size=(n, n)))[0]
        make = lambda: Qb @ np.diag(g.normal(size=n)) @ Qb.T
    elif kind == 'lowrank':  # rank-1 maps u v^T, random per task: no linear span structure
        make = lambda: np.outer(g.normal(size=n), g.normal(size=n))
    s, e = T._linear_tasks(make, n, g, n_sup, 12, n_train, n_sup_samples)
    s = [(x, y + sig_s * g.normal(size=y.shape)) for x, y in s]
    e = [(x, y + sig_t * g.normal(size=y.shape), q, z) for x, y, q, z in e]
    return s, e

def curv(seed, kinks=1, sig=0., n=12, kind='hinge', dup=False, sig_s=None):
    g = np.random.default_rng(seed)
    if kind == 'hinge':
        make = T._curves(g, kinks)
    elif kind == 'sin':
        def make():
            a, w, p = g.uniform(.5, 2), g.uniform(1, 3), g.uniform(0, 6)
            return lambda x: a*np.sin(w*x+p)
    elif kind == 'step':
        def make():
            t, a = g.uniform(-1, 1), g.uniform(.5, 2)
            return lambda x: a*(x > t)
    elif kind == 'noise':  # structureless: y independent of x
        make = lambda: (lambda x: np.zeros_like(x))
    ss = sig if sig_s is None else sig_s
    def pts(f, k, s_):
        x = g.uniform(-2, 2, (k, 1))
        if dup: x = x.round(0)
        y = f(x) + (g.normal(size=x.shape) if kind == 'noise' else s_*g.normal(size=x.shape))
        return x, y
    q = np.linspace(-2, 2, 200)[:, None]
    support = [pts(make(), 64, ss) for _ in range(8)]
    ev = []
    for _ in range(12):
        f = make(); x, y = pts(f, n, sig)
        z = g.normal(size=q.shape) if kind == 'noise' else f(q)
        ev.append((x, y, q, z))
    return support, ev

def row(name, f, gen, seeds=range(10), solvers=(('P21', m.solve), ('base', base.solve), ('sym', sym.solve))):
    t = time.time()
    res = {k: score(f, [gen(j) for j in seeds], s) for k, s in solvers}
    print(f"{name:52s}", '  '.join(f"{k}={v:.4f}" for k, v in res.items()), f"({time.time()-t:.1f}s)", flush=True)

if __name__ == '__main__':
    warnings.simplefilter('ignore')
    FS = (('P21', m.solve), ('base', base.solve))
    print('--- filters: other scramble / sizes')
    row('circ n=8, scramble per seed (not 11)', 'filters', lambda j: filt(j))
    row('circ n=12, scramble per seed', 'filters', lambda j: filt(j, n=12), solvers=FS)
    row('circ n=16, 5-tap', 'filters', lambda j: filt(j, n=16, kind='circ5'), solvers=FS)
    row('circ n=8, N=1 train', 'filters', lambda j: filt(j, n_train=1), solvers=FS)
    row('circ n=8, 3 supports', 'filters', lambda j: filt(j, n_sup=3), solvers=FS)
    row('circ n=8, 2 supports (span too small)', 'filters', lambda j: filt(j, n_sup=2), solvers=FS)
    row('circ n=8, supports with 6 rows (<n, underdet.)', 'filters', lambda j: filt(j, n_sup_samples=6), solvers=FS)
    row('diag in hidden basis (8-dim span), 8 sup', 'filters', lambda j: filt(j, kind='diag'), solvers=FS)
    row('diag in hidden basis, 16 sup', 'filters', lambda j: filt(j, kind='diag', n_sup=16), solvers=FS)
    print('--- filters: noise placement')
    row('circ, noise .1 support only', 'filters', lambda j: filt(j, sig_s=.1), solvers=FS)
    row('circ, noise .1 train only (non-transferable)', 'filters', lambda j: filt(j, sig_t=.1), solvers=FS)
    row('circ, noise .1 both, 16 supports', 'filters', lambda j: filt(j, sig_s=.1, sig_t=.1, n_sup=16), solvers=FS)
    row('circ, noise .1 both, N=1', 'filters', lambda j: filt(j, sig_s=.1, sig_t=.1, n_train=1), solvers=FS)
    row('circ, noise .3 both', 'filters', lambda j: filt(j, sig_s=.3, sig_t=.3), solvers=FS)
    print('--- filters: structureless controls (must not beat base)')
    for ns in (2, 8, 16, 32):
        row(f'iid gaussian, {ns} supports', 'filters', lambda j, ns=ns: filt(j, kind='iid', n_sup=ns), solvers=FS)
    row('symmetric matrices, 8 sup', 'filters', lambda j: filt(j, kind='sym'), solvers=FS)
    row('random rank-1 per task, 8 sup', 'filters', lambda j: filt(j, kind='lowrank'), solvers=FS)
    row('iid gaussian, noise .1, 8 sup', 'filters', lambda j: filt(j, kind='iid', sig_s=.1, sig_t=.1), solvers=FS)
    print('--- curves')
    row('hinge k=1 public-like', 'curves', lambda j: curv(j))
    row('hinge k=2', 'curves', lambda j: curv(j, 2))
    row('hinge k=4', 'curves', lambda j: curv(j, 4))
    row('hinge k=1 n=6', 'curves', lambda j: curv(j, n=6))
    row('hinge k=1 n=3', 'curves', lambda j: curv(j, n=3))
    row('sin', 'curves', lambda j: curv(j, kind='sin'))
    row('step (named-ish failure: not locally linear)', 'curves', lambda j: curv(j, kind='step'))
    row('hinge k=1, x rounded to integers (5 distinct)', 'curves', lambda j: curv(j, dup=True))
    row('hinge k=1, noise .1 train, clean support', 'curves', lambda j: curv(j, sig=.1, sig_s=0))
    row('hinge k=1, clean train, noise .1 support', 'curves', lambda j: curv(j, sig=0, sig_s=.1))
    row('hinge k=1, noise .3 both', 'curves', lambda j: curv(j, sig=.3))
    row('structureless curves (y,z pure noise)', 'curves', lambda j: curv(j, kind='noise'))
    print('--- scale invariance')
    def scaled(j, c):
        s, e = filt(j); return [(x, c*y) for x, y in s], [(x, c*y, q, c*z) for x, y, q, z in e]
    for c in (1e-6, 1e6):
        row(f'filters circ, Y*{c:g}', 'filters', lambda j, c=c: scaled(j, c), solvers=FS)
    def cscaled(j, c):
        s, e = curv(j); return [(x, c*y) for x, y in s], [(x, c*y, q, c*z) for x, y, q, z in e]
    for c in (1e-6, 1e6):
        row(f'curves hinge, Y*{c:g}', 'curves', lambda j, c=c: cscaled(j, c), solvers=FS)
    def xscaled(j, c):
        s, e = curv(j); return [(c*x, y) for x, y in s], [(c*x, y, c*q, z) for x, y, q, z in e]
    for c in (1e-3, 1e3):
        row(f'curves hinge, X*{c:g}', 'curves', lambda j, c=c: xscaled(j, c), solvers=FS)
    print('--- edge cases')
    s, e = T.build('curves', seed=1000); x, y, q, z = e[0]
    for name, xx in [('all-equal x', np.ones_like(x)), ('two distinct x', np.r_[np.zeros((6,1)), np.ones((6,1))]),
                     ('single point', x[:1])]:
        yy = y[:len(xx)]
        try:
            p = m.solve('curves', s, xx, yy)(q); print(name, 'ok finite', np.isfinite(p).all(), p.shape)
        except Exception as ex:
            print(name, 'ERROR', repr(ex))
    try:
        p = m.solve('curves', [(np.ones((5,1)), np.ones((5,1)))]*3, x, y)(q); print('degenerate supports ok', np.isfinite(p).all())
    except Exception as ex:
        print('degenerate supports ERROR', repr(ex))
