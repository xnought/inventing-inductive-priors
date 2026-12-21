"""P23's own probe.data noise settings, adding P14 and symmetry_v1. Run: python -m papers.P23.review_r23_scratch.vs_p14"""
import numpy as np, tasks as T
from papers.P23 import probe as pr, method as m
from papers.P14 import method as p14
from canon.symmetry_v1 import method as sym
for case, fam in [('filters','filters'),('curves','curves'),('four','curves'),('blocks','filters')]:
    for sigma in ([0] if case=='blocks' else [.1,.3]):
        r = []
        for s in range(10):
            S,E = pr.data(case,s,sigma)
            r += [[T.error(fam,M.solve(fam,S,x,y)(q),z) for M in (m,p14,sym)] for x,y,q,z in E]
        print(case, sigma, 'P23 / P14 / sym', np.round(np.mean(r,0),4), flush=True)
