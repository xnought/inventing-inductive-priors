# Minimal polynomial degree of key-value recall on its valid inputs (one-hot keys, values, query).
# Exact (all valid inputs enumerated). Prediction: degree 3 (sum_i <k_i,q> v_i), not 1 or 2.
import itertools, torch
torch.set_default_dtype(torch.float64)
def run(NK,NV,L):
    rows,ys=[],[]
    for keys in itertools.permutations(range(NK),L):
        for vals in itertools.product(range(NV),repeat=L):
            for qi in range(L):
                f=[]
                for i in range(L): f+= [float(keys[i]==a) for a in range(NK)]
                for i in range(L): f+= [float(vals[i]==u) for u in range(NV)]
                f+= [float(keys[qi]==a) for a in range(NK)]
                rows.append(f); ys.append(float(vals[qi]==0))  # output coordinate u=0
    X=torch.tensor(rows); y=torch.tensor(ys); n=X.shape[1]
    out=[]
    for d in (1,2,3):
        cols=[torch.ones(len(X))]+[X[:,list(S)].prod(1) for k in range(1,d+1) for S in itertools.combinations(range(n),k)]
        A=torch.stack(cols,1); sol=torch.linalg.lstsq(A,y[:,None],driver="gelsd").solution
        out.append((d, float(((A@sol).squeeze()-y).pow(2).max())))
    print(f"keys={NK} vals={NV} L={L} inputs={len(X)}  max residual by degree:",
          ", ".join(f"d{d}:{r:.1e}" for d,r in out))
run(3,2,2); run(4,2,2); run(4,2,3)
