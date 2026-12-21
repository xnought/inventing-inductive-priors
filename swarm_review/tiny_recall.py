import torch, torch.nn as nn, time, sys
torch.manual_seed(0)
V,L,D=16,4,32
def recall(b,L):
    keys=torch.rand(b,V//2).argsort(1)[:,:L]; vals=torch.randint(V//2,V,(b,L))
    seq=torch.stack([keys,vals],2).flatten(1); qi=torch.randint(0,L,(b,))
    q=keys.gather(1,qi[:,None]); return torch.cat([seq,q],1), vals.gather(1,qi[:,None]).squeeze(1)
class TF(nn.Module):
    def __init__(s,layers=2):
        super().__init__(); s.e=nn.Embedding(V,D); s.p=nn.Embedding(64,D)
        s.t=nn.TransformerEncoder(nn.TransformerEncoderLayer(D,4,4*D,0.0,batch_first=True),layers); s.o=nn.Linear(D,V)
    def forward(s,x):
        h=s.e(x)+s.p(torch.arange(x.shape[1]))[None]; return s.o(s.t(h)[:,-1])
class Pair(nn.Module):  # tokens = (k_i,v_i) pairs; one softmax attention from query, no positions
    def __init__(s):
        super().__init__(); s.ek=nn.Embedding(V,D); s.ev=nn.Embedding(V,D); s.o=nn.Linear(D,V)
    def forward(s,x):
        k=x[:,0:-1:2]; v=x[:,1:-1:2]; q=x[:,-1]
        a=torch.softmax((s.ek(k)*s.ek(q)[:,None]).sum(-1)*4,1)
        return s.o((a[...,None]*s.ev(v)).sum(1))
class MLP(nn.Module):
    def __init__(s):
        super().__init__(); s.e=nn.Embedding(V,D); s.f=nn.Sequential(nn.Flatten(),nn.Linear(D*(2*L+1),256),nn.ReLU(),nn.Linear(256,V))
    def forward(s,x): return s.f(s.e(x))
def run(name,m,budget):
    opt=torch.optim.Adam(m.parameters(),1e-3); t=time.time(); n=0
    while time.time()-t<budget:
        x,y=recall(256,L); l=nn.functional.cross_entropy(m(x),y); opt.zero_grad(); l.backward(); opt.step(); n+=1
    with torch.no_grad():
        x,y=recall(2000,L); a=(m(x).argmax(1)==y).float().mean().item()
        a2=None
        if name!='mlp' and name!='tf2':
            x,y=recall(2000,2*L); a2=(m(x).argmax(1)==y).float().mean().item()
    print(name,'steps',n,'acc_L',round(a,3),'acc_2L',a2,flush=True)
B=float(sys.argv[1])
run('pair1',Pair(),B); run('mlp',MLP(),B); run('tf2',TF(2),B)
