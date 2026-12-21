"""Reviewer r13: variant curve families built from tasks.py pieces. Run from field/: python papers/P13/r13/variants.py"""
import sys, importlib.util, numpy as np
sys.path.insert(0, '.')
import tasks
def load(p, n):
    s = importlib.util.spec_from_file_location(n, p); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m
P13 = load('papers/P13/method.py', 'p13'); sym = P13.sym; base = load('canon/baseline/method.py', 'base')
NAMES = ['hinge', 'chord', 'corner', 'cubic', 'rbf.12', 'rbf.35']
def fixed(j):
    def solve(fam, sup, X, Y):
        return lambda Xq: list(P13._candidates(X.ravel(), Y.ravel(), Xq.ravel()))[j][:, None]
    return solve

def gen(kind, rng):
    if kind.startswith('kinks'):
        return tasks._curves(rng, int(kind[5:]))
    if kind == 'sine':
        def make():
            w, p, a = rng.uniform(1, 3), rng.uniform(0, 6.3), rng.uniform(.5, 2)
            return lambda x: a * np.sin(w * x + p)
        return make
    if kind == 'noise':      # structureless: y independent of x, fresh per task
        def make():
            tab = {}
            return lambda x: rng.normal(size=x.shape)
        return make
    if kind == 'pulse':      # paper's named failure case
        def make():
            c, h = rng.uniform(-1.5, 1.5), rng.uniform(.5, 2)
            return lambda x: h * np.maximum(0, 1 - np.abs(x - c) / 0.15)
        return make
    if kind == 'step':
        def make():
            t, a, c = rng.uniform(-1, 1), rng.uniform(.5, 2) * rng.choice([-1, 1]), rng.uniform(-1, 1)
            return lambda x: a * (x > t) + c
        return make
    if kind == 'quad':
        def make():
            a, b, c = rng.normal(size=3)
            return lambda x: a * x**2 + b * x + c
        return make
    raise KeyError(kind)

def run(kind, seed, n=12, m_sup=64, n_sup=8, noise=0.0, dup=False, xrange=2.0):
    rng = np.random.default_rng(seed); make = gen(kind, rng)
    def pts(f, m):
        x = rng.uniform(-xrange, xrange, m)
        if dup: x = np.round(x, 1)
        y = f(x)
        if kind == 'noise': return x[:, None], y[:, None], f
        return x[:, None], (y + noise * rng.normal(size=m))[:, None], f
    support = [pts(make(), m_sup)[:2] for _ in range(n_sup)]
    solvers = {'base': base.solve, 'sym': sym.solve, 'P13': P13.solve, **{n_: fixed(j) for j, n_ in enumerate(NAMES)}}
    errs = {k: [] for k in solvers}
    for _ in range(12):
        f = make(); X, Y, _ = pts(f, n); xt = np.linspace(-xrange, xrange, 200)[:, None]
        Yt = f(xt[:, 0])[:, None]
        for k, s in solvers.items():
            try:
                errs[k].append(tasks.error('curves', s('curves', support, X, Y)(xt), Yt))
            except Exception as e:
                errs[k].append(np.nan); errs.setdefault('exc_' + k, []).append(type(e).__name__)
    choice = P13._select(support, n) if True else None
    return {k: np.mean(v) if not k.startswith('exc') else v[0] for k, v in errs.items()}, choice

if __name__ == '__main__':
    configs = [dict(kind='kinks1'), dict(kind='kinks2'), dict(kind='kinks4'), dict(kind='kinks8'),
               dict(kind='kinks1', n=6), dict(kind='kinks1', n=24), dict(kind='kinks4', n=24),
               dict(kind='kinks1', noise=0.1), dict(kind='kinks4', noise=0.1),
               dict(kind='kinks1', m_sup=16, n_sup=2),
               dict(kind='sine'), dict(kind='quad'), dict(kind='step'), dict(kind='pulse'),
               dict(kind='noise'), dict(kind='noise', n=24),
               dict(kind='kinks1', xrange=4.0)]
    if len(sys.argv) > 1: configs = [eval(a) for a in sys.argv[1:]]
    for cfg in configs:
        rows, ch = zip(*(run(seed=s, **cfg) for s in range(10)))
        keys = [k for k in rows[0] if not k.startswith('exc')]
        mean = {k: np.mean([r[k] for r in rows]) for k in keys}
        best_fixed = min(NAMES, key=lambda k: mean[k])
        exc = {k: r[k] for r in rows for k in r if k.startswith('exc')}
        print(cfg, 'choices', [NAMES[c] for c in ch])
        print('   ', ' '.join(f'{k}={mean[k]:.4f}' for k in keys), '| best fixed', best_fixed, exc or '', flush=True)
