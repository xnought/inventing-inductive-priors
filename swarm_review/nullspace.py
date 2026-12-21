# Assumption -> layer compiler check: solve G W = W G for all generators G (linear constraints), report dim + structure.
import numpy as np, itertools
n=6
def null(cons, dim):
    A=np.vstack(cons) if cons else np.zeros((1,dim))
    u,s,vt=np.linalg.svd(A); r=(s>1e-9).sum(); return vt[r:]
def comm(G):  # vec(GW - WG)=0 on W (n x n), row-major vec
    I=np.eye(n); return np.kron(G,I)-np.kron(I,G.T)
def show(name, gens):
    B=null([comm(G) for G in gens], n*n)
    print(f"{name:40s} dim {B.shape[0]}")
    if B.shape[0]<=n:
        W=sum(np.random.randn()*b for b in B).reshape(n,n); print(np.round(W,2))
cyc=np.roll(np.eye(n),1,axis=0)                 # invertible cyclic shift (group Z_n)
nil=np.diag(np.ones(n-1),-1)                    # shift without wrap: non-invertible (monoid N)
swap=np.eye(n)[[1,0]+list(range(2,n))]
show("none (MLP)", [])
show("cyclic shift group -> circular conv", [cyc])
show("truncating shift monoid -> ?", [nil])
show("S_n via 2 generators -> DeepSets", [cyc, swap])
# order-3 S_n-equivariant tensors (bilinear R^n x R^n -> R^n): expected Bell(3)=5
def perm_mat(p): return np.eye(n)[list(p)]
cons=[]
for P in [cyc,swap]:
    K=np.kron(np.kron(P,P),P); cons.append(K-np.eye(n**3))
print("S_n-equivariant bilinear maps R^n x R^n -> R^n: dim", null(cons,n**3).shape[0])
