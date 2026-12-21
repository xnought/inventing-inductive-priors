"""Role-variant stress test for recall (public generator style; all variants are mine, none hidden).
uv run -q --with numpy --with scipy python papers/P22/dev/stress.py [ablate]"""
import sys, importlib.util, numpy as np
sys.path.insert(0, '.')
import tasks as T

def load(p, n):
    s = importlib.util.spec_from_file_location(n, p); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m
P22 = load('papers/P22/method.py', 'p22'); SYM = load('canon/symmetry_v1/method.py', 'sym'); BASE = load('canon/baseline/method.py', 'base')

def gen(rng, m, variant, L=4, K=8, U=8, kp=None, vp=None, posperm=None):
    if variant == 'long': L, K, U = 8, 16, 16
    keys = np.stack([rng.permutation(K)[:L] for _ in range(m)])
    vals = np.stack([rng.permutation(U)[:L] for _ in range(m)]) if variant == 'reverse' else rng.integers(0, U, (m, L))
    qi = rng.integers(0, L, m); r = np.arange(m)
    kk, vv = kp[keys], K + vp[vals]
    q, y = kk[r, qi], vv[r, qi]
    if variant == 'reverse': q, y = vv[r, qi], kk[r, qi]
    if variant == 'counterfactual':  # answer is a random value of the row, unrelated to the query
        y = vv[r, rng.integers(0, L, m)]
    if variant == 'flip':  # each pair independently in (k,v) or (v,k) order
        f = rng.random((m, L)) < .5
        a, b = np.where(f, vv, kk), np.where(f, kk, vv)
        return np.concatenate([np.stack([a, b], 2).reshape(m, -1), q[:, None]], 1), y
    if variant == 'jitter':  # failure case: a filler token sits between key and value in half the pairs
        rows = []
        for i in range(m):
            t = []
            for l in range(L):
                t += [kk[i, l]] + ([K + U + rng.integers(0, 4)] if rng.random() < .5 else []) + [vv[i, l]]
            rows.append(t + [K + U + 4] * (3 * L - len(t)) + [q[i]])  # pad to fixed width
        return np.array(rows), y
    if variant == 'swap': pairs = np.stack([vv, kk], 2).reshape(m, -1)
    elif variant == 'blocks': pairs = np.concatenate([kk, vv], 1)
    elif variant == 'gap':
        fill = K + U + rng.integers(0, 4, (m, L)); pairs = np.stack([kk, fill, vv], 2).reshape(m, -1)
    else: pairs = np.stack([kk, vv], 2).reshape(m, -1)
    seq = np.concatenate([q[:, None], pairs], 1) if variant == 'qfirst' else np.concatenate([pairs, q[:, None]], 1)
    if posperm is not None: seq = seq[:, posperm]
    return seq, y

def build(variant, seed):
    rng = np.random.default_rng(seed); K = U = 16 if variant == 'long' else 8
    width = gen(rng, 1, variant, kp=np.arange(K), vp=np.arange(U))[0].shape[1]
    pp = rng.permutation(width) if variant == 'scrambled' else None
    task = lambda m, kp, vp: gen(rng, m, variant, kp=kp, vp=vp, posperm=pp)
    support = [task(200, rng.permutation(K), rng.permutation(U)) for _ in range(4)]
    evals = []
    for _ in range(6):
        kp, vp = rng.permutation(K), rng.permutation(U)
        X, Y = task(30, kp, vp); Xt, Yt = task(300, kp, vp); evals.append((X, Y, Xt, Yt))
    return support, evals

def score(solve, variant, seeds=range(1000, 1010)):
    out = []
    for s in seeds:
        sup, ev = build(variant, s)
        out.append(np.mean([T.error('recall', solve('recall', sup, X, Y)(Xt), Yt) for X, Y, Xt, Yt in ev]))
    return np.mean(out)

VARIANTS = ['public', 'swap', 'qfirst', 'blocks', 'gap', 'reverse', 'long', 'scrambled', 'flip', 'jitter', 'counterfactual']
if __name__ == '__main__':
    if 'ablate' in sys.argv:
        import types
        def variant_solver(**kw):
            def solve(f, sup, X, Y):
                old = {k: getattr(P22, k) for k in kw}
                for k, v in kw.items(): setattr(P22, k, v)
                try:
                    pr = P22.solve(f, sup, X, Y)
                finally:
                    for k, v in old.items(): setattr(P22, k, v)
                return pr
            return solve
        orig_table, orig_predict = P22._table, P22._predict
        def table_last(rows, ys, qp):  # only the last position may be the query
            return orig_table(rows, ys, qp) * (qp == rows.shape[1] - 1)
        def no_support(f, sup, X, Y): return P22.solve(f, [], X, Y)
        def table_offset(rows, ys, qp):  # replace the free table by one shared offset (canon's +-1 / any d)
            C = orig_table(rows, ys, qp); T_ = C.shape[0]
            d = max(range(-T_ + 1, T_), key=lambda d: sum(C[j, j + d] for j in range(T_) if 0 <= j + d < T_))
            D = np.zeros_like(C)
            for j in range(T_):
                if 0 <= j + d < T_: D[j, j + d] = 1
            return D
        arms = {'P22 full': P22.solve, 'query position fixed to last': variant_solver(_table=table_last),
                'table -> one shared offset': variant_solver(_table=table_offset),
                'no support (30 train rows only)': no_support}
    else:
        arms = {'baseline': BASE.solve, 'canon/symmetry_v1': SYM.solve, 'P22': P22.solve}
    print('| arm | ' + ' | '.join(VARIANTS) + ' |')
    for name, f in arms.items():
        print(f'| {name} | ' + ' | '.join(f'{score(f, v):.2f}' for v in VARIANTS) + ' |', flush=True)
