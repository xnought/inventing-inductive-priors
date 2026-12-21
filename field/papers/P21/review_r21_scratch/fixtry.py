"""Try a noise-aware rank cutoff in place of the eps cutoff (referee suggestion). Run with -m from field/."""
import warnings, numpy as np
from unittest.mock import patch
from papers.P21 import method as m
from papers.P21.review_r21_scratch.stress import filt, score
from canon.baseline import method as base
warnings.simplefilter('ignore')
from scipy.optimize import brentq
def fit2(K, y, sigma, guard, allowance=2, reject_saturated=True):
    d, U = np.linalg.eigh(K)
    # directions whose energy is below the noise radius cannot be certified: drop them
    keep = d > max(np.finfo(float).eps * len(d) * d.max(), (sigma ** 2) * len(y))
    K2 = (U[:, keep] * d[keep]) @ U[:, keep].T
    return m.__dict__['_orig_fit'](K2, y, sigma, guard, allowance, reject_saturated)
m._orig_fit = m.fit
def p21fix(f, s, x, y):
    with patch.object(m, 'fit', fit2):
        W = m.filters(s, x, y)
    return lambda q: q @ W
for name, gen in [('public-like circ clean', lambda j: filt(j)),
                  ('circ noise .1, 8 sup', lambda j: filt(j, sig_s=.1, sig_t=.1)),
                  ('circ noise .1, 16 sup', lambda j: filt(j, sig_s=.1, sig_t=.1, n_sup=16)),
                  ('circ noise .1, N=1', lambda j: filt(j, sig_s=.1, sig_t=.1, n_train=1)),
                  ('iid 16 sup', lambda j: filt(j, kind='iid', n_sup=16)),
                  ('iid noise .1 16 sup', lambda j: filt(j, kind='iid', n_sup=16, sig_s=.1, sig_t=.1)),
                  ('iid noise .1 8 sup', lambda j: filt(j, kind='iid', sig_s=.1, sig_t=.1))]:
    data = [gen(j) for j in range(10)]
    print(f"{name:28s} P21={score('filters', data, m.solve):.4f} fix={score('filters', data, p21fix):.4f} base={score('filters', data, base.solve):.4f}")
