import sys, tempfile, subprocess
from pathlib import Path
sys.path.insert(0,'.')
import replicate as r, numpy as np
def score(folder,f,seed):
    S,E=r.T.build(f,seed=seed)
    data=dict(family=f,k=len(S),ne=len(E))
    for i,(x,y) in enumerate(S):
        data[f's{i}x'],data[f's{i}y']=x,y
    for j,(x,y,t,_) in enumerate(E):
        data[f'e{j}x'],data[f'e{j}y'],data[f'e{j}t']=x,y,t
    with tempfile.TemporaryDirectory(dir='/private/tmp') as d:
        a,b=Path(d)/'a.npz',Path(d)/'b.npz'
        np.savez(a,**data)
        subprocess.run([sys.executable,'-B','-c',r.RUNNER,a,b,folder+'/method.py'],check=True,timeout=r.LIMIT)
        with np.load(b) as z:
            return np.mean([r.T.error(f,z[f'p{j}'],u) for j,(_,_,_,u) in enumerate(E)])
for folder in ('papers/P24','papers/P14','canon/symmetry_v1'):
    for f in r.T.FAMILIES:
        v=[score(folder,f,s) for s in range(1000,1006 if folder=='papers/P24' else 1003)]
        print(folder,f,np.round(v,6),np.mean(v[:3]),flush=True)
