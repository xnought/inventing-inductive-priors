"""Public-only ablations and stress tests. Run python -m papers.P23.probe."""
import numpy as np
import tasks as T
from . import method as m
from papers.P12 import method as p12
from papers.P13 import method as p13
from canon.baseline import method as base


def data(case, seed, sigma):
    g = np.random.default_rng(seed)
    if case in T.FAMILIES:
        S,E = T.build(case, seed=seed)
    elif case == 'dense':
        S,E = T._linear_tasks(lambda:g.normal(size=(8,8)),8,g,8,12,2)
    elif case == 'blocks':
        a,b = [np.linalg.qr(g.normal(size=(8,8)))[0] for _ in range(2)]
        mask = np.arange(8)//2
        S,E = T._linear_tasks(lambda:a@(g.normal(size=(8,8))*(mask[:,None]==mask))@b.T,8,g,8,12,2)
    else:
        make = T._curves(g,4)
        def sample(f,n):
            x = g.uniform(-2,2,(n,1))
            return x,f(x)
        S = [sample(make(),64) for _ in range(8)]
        q = np.linspace(-2,2,200)[:,None]
        E = []
        for _ in range(12):
            f = make()
            E.append((*sample(f,12),q,f(q)))
    rng = np.random.default_rng(3000+seed)
    def noisy(y):
        if case=='recall':
            return np.where(rng.random(y.shape)<sigma,rng.permutation(y),y)
        return y+sigma*rng.standard_normal(y.shape)
    return [(x,noisy(y)) for x,y in S],[(x,noisy(y),q,z) for x,y,q,z in E]


def trial(case,seed,sigma):
    S,E=data(case,seed,sigma)
    family = dict(four='curves',dense='filters',blocks='filters').get(case,case)
    results=[]
    for x,y,q,z in E:
        args = family,S,x,y
        rules=[m.solve(*args)]
        if family!='recall':
            rules += [m.fit(*args,shrink=False),m.fit(*args,fixed=0),m.fit(*args,fixed=1),
                      (p13 if family=='curves' else p12).solve(*args)]
        rules += [base.solve(*args)]
        results.append([T.error(family,p(q),z) for p in rules])
    return np.mean(results,0)


if __name__=='__main__':
    np.set_printoptions(precision=6,suppress=True)
    for case in T.FAMILIES:
        vals=np.array([trial(case,s,0) for s in range(1000,1003)])
        print(case,vals[:,0],vals.mean(0),flush=True)
    for case in ['filters','dense','blocks','recall','curves','four']:
        for sigma in ([0] if case in ['dense','blocks'] else [0,1e-5,.1,.3,.5] if case=="filters" else [0,.1,.3] if case!="recall" else [.5]):
            print(case,sigma,np.mean([trial(case,s,sigma) for s in range(10)],0),flush=True)
    for case in ['filters','curves','four']:
        family = 'curves' if case=='four' else case
        errors = []
        for seed in range(10):
            S,_ = data(case,seed,0)
            _,E = data(case,seed,.1)
            errors.extend(T.error(family,m.solve(family,S,x,y)(q),z) for x,y,q,z in E)
        print(case,'clean support only',np.mean(errors))
