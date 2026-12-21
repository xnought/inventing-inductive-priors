"""Reviewer r13: public-seed decomposition, edge cases and the corner-exactness claim."""
import sys, numpy as np, warnings
warnings.filterwarnings('ignore')
sys.path.insert(0, '.'); sys.path.insert(0, 'papers/P13/r13')
import tasks
from variants import P13, sym, fixed, NAMES
# 1) On replicator seeds 1000-1019 (tasks.build, identical to replicate.py), what does P13 pick, and how do fixed candidates score?
tot = {k: [] for k in ['sym', 'P13'] + NAMES}; picks = []
for s in range(1000, 1020):
    sup, ev = tasks.build('curves', 'public', s)
    picks.append(NAMES[P13._select(sup, 12)])
    for k in tot:
        f = {'sym': sym.solve, 'P13': P13.solve}.get(k) or fixed(NAMES.index(k))
        tot[k].append(np.mean([tasks.error('curves', f('curves', sup, X, Y)(Xt), Yt) for X, Y, Xt, Yt in ev]))
print('public picks', picks)
print('public means', {k: round(float(np.mean(v)), 4) for k, v in tot.items()})
print('seed1002', {k: round(v[2], 4) for k, v in tot.items()})
# 2) corner exactness: one kink inside a gap, straight neighbours
x = np.array([-2, -1.5, -1, -.5, 0, .5, 1, 1.5, 2.]); f = lambda z: 1.3 * np.maximum(z - .23, 0) - .4
q = np.linspace(-2, 2, 401)
c = list(P13._candidates(x, f(x), q))[2]
print('corner exact single kink, max abs err', np.abs(c - f(q)).max())
f2 = lambda z: 1.3 * np.maximum(z - .23, 0) - 0.9 * np.maximum(z - 0.4, 0)   # two kinks in adjacent region
print('two kinks in one gap, max abs err', np.abs(list(P13._candidates(x, f2(x), q))[2] - f2(q)).max())
# 3) edge cases
rng = np.random.default_rng(0); make = tasks._curves(rng)
def sample(f, m, dup=False):
    xx = rng.uniform(-2, 2, m); xx = np.round(xx, 1) if dup else xx
    return xx[:, None], f(xx)[:, None]
sup = [sample(make(), 64) for _ in range(8)]
for label, X, Y, S in [
    ('duplicate x in train', *sample(make(), 12, True), sup),
    ('duplicate x in support', *sample(make(), 12), [sample(make(), 64, True) for _ in range(8)]),
    ('n=3', *sample(make(), 3), sup),
    ('n=2', *sample(make(), 2), sup),
    ('support has only 12 points (= n)', *sample(make(), 12), [sample(make(), 12) for _ in range(8)]),
    ('support has 10 points (< n)', *sample(make(), 12), [sample(make(), 10) for _ in range(8)]),
    ('empty support', *sample(make(), 12), []),
]:
    try:
        p = P13.solve('curves', S, X, Y)(np.linspace(-2, 2, 50)[:, None])
        print(label, '-> ok, finite', np.isfinite(p).all(), 'choice', P13._last[1] if P13._last else None)
    except Exception as e:
        print(label, '-> EXCEPTION', type(e).__name__, str(e)[:100])
