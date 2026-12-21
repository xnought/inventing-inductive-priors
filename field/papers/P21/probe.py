"""Run from field with python -m papers.P21.probe."""
import numpy as np
import tasks as T
from . import method as m
from canon.baseline import method as base


def scores(f, data, solvers):
    return np.array([[np.mean([T.error(f, fit(f,s,x,y)(q),z) for x,y,q,z in e])
                      for fit in solvers] for s,e in data])


def linear(seed, kind, sigma=0):
    g = np.random.default_rng(seed)
    if kind == 'public':
        s,e = T.build('filters',seed=seed)
    else:
        if kind == 'perm':
            make = lambda: np.eye(8)[g.permutation(8)] * g.normal(size=8)
        elif kind in ('iid','iid16'):
            make = lambda: g.normal(size=(8,8))
        else:
            B = g.normal(size=(kind,8,8))
            make = lambda: np.einsum('i,ijk->jk',g.normal(size=kind),B)
        s,e = T._linear_tasks(make,8,g,16 if kind=="iid16" else 8,12,2)
    def noisy(x,y):
        return x,y+sigma*g.normal(size=y.shape)
    return [noisy(x,y) for x,y in s],[(*noisy(x,y),q,z) for x,y,q,z in e]


def curves(seed, sigma=0, dup=False):
    # Match P13 referee's kinks4 design, with clean queries.
    g = np.random.default_rng(seed)
    make = T._curves(g,4)
    def pts(f,n):
        x = g.uniform(-2,2,(n,1))
        if dup:
            x = x.round(1)
        return x,f(x)+sigma*g.normal(size=x.shape)
    q = np.linspace(-2,2,200)[:,None]
    support = [pts(make(),64) for _ in range(8)]
    evals = []
    for _ in range(12):
        f = make()
        evals.append((*pts(f,12),q,f(q)))
    return support,evals


def ablations(f, data):
    from unittest.mock import patch
    original = m.fit
    def variant(mode):
        def fit(k,y,sigma,guard):
            return original(k,y,0 if mode=='exact' else sigma,
                            guard and mode!='unguarded',1 if mode=='tight' else 2,mode!='saturated')
        with patch.object(m,'fit',fit):
            return scores(f,data,[m.solve]).mean()
    full = scores(f,data,[m.solve,base.solve])
    print(f, 'full/base', full.mean(0).round(6), 'exact',round(variant('exact'),6),
          'unguarded',round(variant('unguarded'),6))
    if f=='filters':
        print('tight',round(variant('tight'),6),'allow saturated',round(variant('saturated'),6))
    if f=='curves':
        print('sym',scores(f,data,[m.sym.solve]).mean())
    return full


if __name__ == '__main__':
    for f in T.FAMILIES:
        print(ablations(f,[T.build(f,seed=j) for j in range(1000,1003)]).round(6))
    for kind,sigma in [('public',1e-6),('public',.1),('iid',0),('iid16',0),('perm',0),(8,0),(9,0),(16,0)]:
        print(kind,sigma)
        ablations('filters',[linear(j,kind,sigma) for j in range(10)])
    for noise,dup in [(0,False),(.1,False),(0,True)]:
        print(noise,dup)
        ablations('curves',[curves(j,noise,dup) for j in range(10)])
    s,e = T.build('curves',seed=1002)
    x,y,q,z = e[7]
    print('task 7',T.error('curves',m.curves(s,x,y)(q),z))
    assert np.allclose(m.curves(s,np.ones_like(x),y)(q), y.mean())
