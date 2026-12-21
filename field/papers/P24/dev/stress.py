"""Stress families for P24 vs P14 vs baseline (public generators only; no hidden data).
usage: python papers/P24/dev/stress.py [family ...]   (run from field root)"""
import sys, importlib.util, numpy as np, collections
sys.path.insert(0, '.')
import tasks as T
def load(p, name):
    s = importlib.util.spec_from_file_location(name, p); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m
P24 = load('papers/P24/method.py', 'p24'); P14 = load('papers/P14/method.py', 'p14'); BASE = load('canon/baseline/method.py', 'base')

def filt(kind, g, n=8):
    Q = np.eye(n)[g.permutation(n)]
    if kind == 'public':   return lambda: Q.T @ T.circulant(n, {o: g.normal() for o in (-1, 0, 1)}) @ Q
    if kind == 'circ8':    return lambda: Q.T @ T.circulant(n, {o: g.normal() for o in range(n)}) @ Q
    if kind == 'rot':
        R = np.linalg.qr(g.normal(size=(n, n)))[0]; return lambda: R.T @ T.circulant(n, {o: g.normal() for o in (-1, 0, 1)}) @ R
    if kind == 'row2':
        V = g.normal(size=(2, n)); return lambda: g.normal(size=(n, 2)) @ V
    if kind == 'col2':
        U = g.normal(size=(n, 2)); return lambda: U @ g.normal(size=(2, n))
    if kind == 'block44':
        R = np.linalg.qr(g.normal(size=(n, n)))[0]
        def mk():
            W = np.zeros((n, n)); W[:4, :4] = g.normal(size=(4, 4)); W[4:, 4:] = g.normal(size=(4, 4)); return R.T @ W @ R
        return mk
    if kind == 'diag':      # dim 8 commutative family: diagonal in a hidden basis
        R = np.linalg.qr(g.normal(size=(n, n)))[0]; return lambda: R.T @ np.diag(g.normal(size=n)) @ R
    if kind == 'firstrow':  # order condition holds (8 <= 16), rank condition fails (rank 2)
        return lambda: np.outer(np.eye(n)[0], g.normal(size=n))
    if kind == 'iid':      return lambda: g.normal(size=(n, n))
    if kind.startswith('dim'):
        d = int(kind[3:]); B = g.normal(size=(d, n, n)); return lambda: np.einsum('i,ijk->jk', g.normal(size=d), B)
    raise KeyError(kind)

def curve(kind, g):
    if kind.startswith('k'): return T._curves(g, int(kind[1:]))()
    if kind == 'sin':
        a, b, c = g.uniform(.5, 2), g.uniform(1, 4), g.uniform(-np.pi, np.pi); return lambda x: a * np.sin(b * x + c)
    if kind == 'noise': return lambda x: g.normal(size=len(x))
    raise KeyError(kind)

def build(kind, seed, sigma=0.0):
    g = np.random.default_rng(seed)
    if kind.startswith('c_'):
        k = kind[2:]
        def pts(f, m):
            x = g.uniform(-2, 2, m) if m != 200 else np.linspace(-2, 2, m); return x[:, None], f(x)[:, None]
        S = [pts(curve(k, g), 64) for _ in range(8)]
        E = [(*pts(f, 12), *pts(f, 200)) for f in [curve(k, g) for _ in range(12)]]
        fam = 'curves'
    else:
        S, E = T._linear_tasks(filt(kind, g), 8, g, 8, 12, 2); fam = 'filters'
    if sigma:
        nz = lambda y: y + g.normal(0, sigma, y.shape)
        S = [(x, nz(y)) for x, y in S]; E = [(x, nz(y), t, u) for x, y, t, u in E]   # test targets stay clean
    return fam, S, E

def score(m, fam, S, E):
    return np.mean([T.error(fam, m.solve(fam, S, x, y)(t), u) for x, y, t, u in E])

if __name__ == '__main__':
    kinds = sys.argv[1:] or ['public', 'circ8', 'rot', 'diag', 'row2', 'col2', 'block44', 'firstrow', 'iid',
                             'dim6', 'dim7', 'dim8', 'dim9', 'dim12', 'dim16', 'c_k1', 'c_k2', 'c_k3', 'c_k6', 'c_sin', 'c_noise']
    seeds = range(201, 206)
    for kind in kinds:
        sigma = 0.0
        if '@' in kind: kind, sigma = kind.split('@'); sigma = float(sigma)
        rows, picks = [], collections.Counter()
        for sd in seeds:
            fam, S, E = build(kind, sd, sigma)
            r = []
            for m in (BASE, P14, P24):
                for c in ('_cache',):
                    getattr(m, c, {}).clear() if hasattr(m, c) else None
                if hasattr(m, 'sym'): m.sym._cache.clear()
                r.append(score(m, fam, S, E))
                if m is P24: picks[str(P24._cache.get('last', ('?',))[0])] += 1
            rows.append(r)
        b, p14, p24 = np.mean(rows, 0)
        print(f"{kind + ('@' + str(sigma) if sigma else ''):12s} base {b:.4f}  P14 {p14:.4f}  P24 {p24:.4f}   P24 last pick {dict(picks)}", flush=True)
