"""Compare P21 with accepted P12/P13/P14 on the rows where P21 falls to baseline. Run from field/ with -m."""
import importlib.util, warnings, numpy as np
from unittest.mock import patch
import tasks as T
from papers.P21 import method as m
from papers.P21.review_r21_scratch.stress import filt, curv, score
from canon.baseline import method as base
warnings.simplefilter('ignore')
def load(p):
    s = importlib.util.spec_from_file_location(p.replace('/', '_'), p); mod = importlib.util.module_from_spec(s); s.loader.exec_module(mod); return mod
P12, P13, P14 = (load(f'papers/P1{i}/method.py') for i in (2, 3, 4))
orig = m.fit
def unsat(K, y, sigma, guard, allowance=2, reject_saturated=True):
    return orig(K, y, sigma, guard, allowance, False)
def p21_unsat(f, s, x, y):
    with patch.object(m, 'fit', unsat):
        W = m.filters(s, x, y) if f == 'filters' else None
    return (lambda q: q @ W) if f == 'filters' else m.solve(f, s, x, y)
rows = [('filters circ noise .1 both, 8 sup', 'filters', lambda j: filt(j, sig_s=.1, sig_t=.1)),
        ('filters circ noise .1 both, 16 sup', 'filters', lambda j: filt(j, sig_s=.1, sig_t=.1, n_sup=16)),
        ('filters circ noise .1 both, N=1', 'filters', lambda j: filt(j, sig_s=.1, sig_t=.1, n_train=1)),
        ('filters circ noise .01 both, 16 sup', 'filters', lambda j: filt(j, sig_s=.01, sig_t=.01, n_sup=16)),
        ('filters iid 16 sup (control)', 'filters', lambda j: filt(j, kind='iid', n_sup=16)),
        ('filters iid noise .1, 16 sup (control)', 'filters', lambda j: filt(j, kind='iid', n_sup=16, sig_s=.1, sig_t=.1)),
        ('curves k=1 noise .1 train, clean support', 'curves', lambda j: curv(j, sig=.1, sig_s=0)),
        ('curves k=1 noise .1 both', 'curves', lambda j: curv(j, sig=.1)),
        ('curves k=4 noise .1 both', 'curves', lambda j: curv(j, 4, sig=.1)),
        ('curves k=1 n=6', 'curves', lambda j: curv(j, n=6)),
        ('curves sin', 'curves', lambda j: curv(j, kind='sin'))]
for name, f, gen in rows:
    data = [gen(j) for j in range(10)]
    S = [('P21', m.solve), ('base', base.solve), ('P12', P12.solve), ('P14', P14.solve)]
    S += [('P21-unsat', p21_unsat)] if f == 'filters' else [('P13', P13.solve)]
    out = []
    for k, s in S:
        try: out.append(f"{k}={score(f, data, s):.4f}")
        except Exception as ex: out.append(f"{k}=ERR({type(ex).__name__})")
    print(f"{name:44s}", '  '.join(out), flush=True)
