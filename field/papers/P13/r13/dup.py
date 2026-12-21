"""Reviewer r13: duplicate x (discretised inputs) with a support that selects the cubic / corner."""
import sys, numpy as np, warnings
warnings.filterwarnings('ignore'); sys.path.insert(0, '.'); sys.path.insert(0, 'papers/P13/r13')
import tasks
from variants import P13, NAMES
for k in (1, 4):
    rng = np.random.default_rng(3); make = tasks._curves(rng, k)
    s = lambda f, m, r: (lambda x: (x[:, None], f(x)[:, None]))(np.round(rng.uniform(-2, 2, m), r))
    sup = [s(make(), 64, 6) for _ in range(8)]
    print('kinks', k, 'choice', NAMES[P13._select(sup, 12)])
    for r in (6, 1, 0):
        try:
            f = make(); X, Y = s(f, 12, r); p = P13.solve('curves', sup, X, Y)(np.linspace(-2, 2, 200)[:, None])
            print('  train x rounded to', r, 'decimals: unique', len(np.unique(X)), 'err', round(tasks.error('curves', p, f(np.linspace(-2, 2, 200))[:, None]), 4))
        except Exception as e:
            print('  train x rounded to', r, 'decimals: EXCEPTION', type(e).__name__, str(e)[:80])
