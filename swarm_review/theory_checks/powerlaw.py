# Trainability check: (x+w)*b fits almost every line, but GD time to fit line (m,c) scales ~1/m^2.
# Prediction: mean loss over the family m,c ~ U(-3,3) decays like T^(-1/2) (heavy tail of slow tasks),
# while w*x+b decays exponentially. Same setup as experiment2 (N=16, x in [-2,2], lr 0.05, init 0).
import torch
torch.manual_seed(0)
K,N,LR=4096,16,0.05
x=torch.linspace(-2,2,N).reshape(1,N,1).expand(K,N,1)
m=torch.empty(K,1,1).uniform_(-3,3); c=torch.empty(K,1,1).uniform_(-3,3); y=m*x+c
def run(f,init):
    w=torch.full((K,1,1),init[0],requires_grad=True); b=torch.full((K,1,1),init[1],requires_grad=True)
    opt=torch.optim.SGD([w,b],LR); out={}
    for t in range(1,20001):
        loss=((f(x,w,b)-y)**2).mean(dim=(1,2)); opt.zero_grad(); loss.sum().backward(); opt.step()
        if t in (100,300,1000,3000,10000,20000): out[t]=loss.mean().item()
    return out
for name,f,init in [("w*x+b",lambda x,w,b:w*x+b,(0.,0.)),("(x+w)*b init0",lambda x,w,b:(x+w)*b,(0.,0.)),("(x+w)*b init(0,1)",lambda x,w,b:(x+w)*b,(0.,1.))]:
    r=run(f,init); print(name, {k:f"{v:.2e}" for k,v in r.items()})
    ks=sorted(r); import math
    for a,bb in zip(ks,ks[1:]):
        if r[a]>0 and r[bb]>0: print(f"   slope log-loss/log-T {a}->{bb}: {math.log(r[bb]/r[a])/math.log(bb/a):.2f}")
