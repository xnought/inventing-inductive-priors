import sys; sys.argv=[sys.argv[0],'0']
exec(open('tiny_recall.py').read().split("B=float")[0])
import torch,time,torch.nn as nn
L=int(__import__('os').environ['LL']); N=int(__import__('os').environ['NN'])
globals()['L']=L
Xtr,Ytr=recall(N,L)
def runf(name,m,budget):
    opt=torch.optim.Adam(m.parameters(),1e-3); t=time.time(); n=0
    while time.time()-t<budget:
        i=torch.randint(0,N,(256,)); l=nn.functional.cross_entropy(m(Xtr[i]),Ytr[i]); opt.zero_grad(); l.backward(); opt.step(); n+=1
    with torch.no_grad():
        x,y=recall(2000,L); a=(m(x).argmax(1)==y).float().mean().item()
        tr=(m(Xtr[:2000]).argmax(1)==Ytr[:2000]).float().mean().item()
    print(f"L={L} N={N}",name,'steps',n,'train',round(tr,3),'test',round(a,3),flush=True)
for nm,M in [('pair1',Pair),('mlp',MLP),('tf2',lambda:TF(2))]: runf(nm,M(),20)
