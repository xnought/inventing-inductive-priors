# P14 referee report

**Accept with fixes**, conditional on the editor's held-out gate. Strong evidence for useful adaptation across families, no public generator leak found, and the three formal results check. Require corrections to the identifiability claim, validation protocol, fallback guarantee and hinge diagnosis before acceptance. I evaluated public and independently constructed tasks only.

## Public claims

From field root I ran the following with a writable local uv cache and bytecode disabled. Copies preserve the canon import and isolate the replicator's JSON writes.

```sh
D=$(mktemp -d)
for p in papers/P14 canon/symmetry_v1; do
  mkdir -p "$D/$p"
  cp "$p/method.py" "$D/$p/"
done
for p in papers/P14 canon/symmetry_v1; do
  uv run -q --with numpy --with scipy python replicate.py "$D/$p" --seeds 6
  cat "$D/$p/replication.json"
done
```

**Supported** for seeds 1000–1002. Both methods returned all zeros to four places on filters and recall for all six seeds. Curve output for seeds 1000–1005 follows.

|Method|1000|1001|1002|1003|1004|1005|Mean of six|
|---|---:|---:|---:|---:|---:|---:|---:|
|P14|0|.0065|0|0|0|.0030|.0016|
|symmetry_v1|0|.0050|.1667|.0001|.0001|.0002|.0287|

Unrounded first-three means round to .0022 and .0572 as claimed. CANON.md's .00 does not reproduce on that trio. P14 took 2.4 / .7 / 4.2 seconds summed across six seeds per family. **Unsupported** as a general public improvement over canon on both families. Filters tie, and on the three new curve seeds canon wins on average. P14 picked one hinge without linear term on all six. Public gains alone do not establish a benefit from adaptive selection.

**Supported** for the single clipped error, **unsupported** for its diagnosis. Diagnostic scripts below show seed 1002, zero-based task 7, canon sign −1, knot −.6, one nonzero hinge entry .04015358, slope 9.26191. This two-column design has full rank. An all-zero column would get minimum-norm weight zero. Adding 1e−8 ridge at that fixed knot still scores 2.0. P14 picks knot −.333814 and slope 1.21679, scoring 7.38e−7. Replacing its batched solve by unregularized lstsq during one-hinge search gives knot −.637870, slope 162.865 and error 2.0. Ridge helps knot selection here. The extrapolation problem comes from only one point on the active side.

## Method and leak audit

I read numbered source via `nl -ba papers/P14/method.py` alongside tasks.py and both canon methods, and inspected S06/07/09/11/13 and GroupEquivariant.lean.

- **Supported** for the listed model types and reuse. Lines 15–21 load only the disclosed external canon/symmetry_v1/method.py. Lines 25–73 implement support least squares, linear basis fits, uncentered SVD, shared row space and regularized empirical Gaussian conditioning. Dense and straight-line baseline fits are reimplemented. Lines 108–166 implement grid search with greedy extensions and refinement for 0–4 knots. The one-hinge class matches canon, though fitting differs. Lines 199–204 dispatch by declared family and array shape, delegating recall unchanged. S09 and S06/07 motivate sharing and symmetry, S11 is an analogy to search, S13 and GroupEquivariant are background. Lean imports only Mathlib.
- **Unsupported** for strict leave-one-task-out validation and always using the best. Lines 76–95 compute the symmetry basis on all support labels before splitting, ignoring the reduced set in line 55. Other learned filter fits exclude the scored task. Curves use all support input extrema for the grid, including validation inputs. This is internal validation contamination only. Filters minimize six-split mean clipped error. Curves use three splits and first error ≤ 1.1 × minimum **plus .001** (169–184). Recall uses neither. Diagnostics on seed 1002 show span1 through span6 only, winner span5. Line 56 excludes k=m−1. The n≤8 cutoff at line 80 matches public size and avoids factorial search. Larger sizes still worked below. No seed 11, fixed scramble, test-label access or generator lookup. Seed 0 at 101/192 controls splits only.
- **Unsupported** for automatic baseline equality. Lines 98–104 and 187–195 cache by the first support pair and N only, so changing later tasks can reuse a stale choice or basis. A candidate can also win by chance. See controls below.

## Formal claims

`export PATH=$HOME/.elan/bin:$PATH; cd ../PriorProofs; lake env lean ../field/papers/P14/Identifiability.lean` exited 0. Each of not_identifiable, identifiable_of_injective and span_finrank_le printed dependencies [propext, Classical.choice, Quot.sound]. **Supported** for dimension > Nn implying ambiguity, injectivity implying uniqueness of exact fits, and span dimension ≤ m. No sorry. Recovery by exact noiseless least squares with truth in V follows mathematically. The file does not formalize a solver.

**Unsupported** for sufficiency “by the theorem” or inability of eight maps to reveal dimension eight. With n=8, N=2, the eight-dimensional space with only the first output row free has observed rank 2 in the diagnostic. Generic random bases did have full observed rank through 16 in every trial below. Seven maps per fold imply an upper bound of seven for their span. P14 tests only six. Fitting directly in the full support span on fresh random dimensions 7 and 8 gave errors 2.14e−29 and 4.29e−29. The reported gap confounds model selection with what the support reveals.

## Independent stress tests

Seeds 201–205, 12 evaluation tasks each, public sizes unless specified. Columns give baseline, canon, P14. The paper supplies neither stress seeds nor complete generators. Exact stress numbers are **unverified**. Verdicts concern the stated effects.

|Task|Baseline|Canon|P14|Assessment|
|---|---:|---:|---:|---|
|Random orthogonal conjugation|.75315|.75315|0|Supported|
|Signed permutation|.74099|.74099|0|Supported|
|Shared rank-two input|.74943|.74943|0|Supported, row2 five times|
|σ=.5 on support, train and test outputs|.85190|.85190|.21512|Gain supported, .08 not reproduced. Canon uses 1e−6 tolerance, P14 picked span3 each time|
|Independent Gaussian maps|.76718|.76718|.76718|Supported here, dense five times|
|Rescramble n=5|.60866|0|0|Transfers|
|Rescramble n=10|.79799|skipped|0|Transfers beyond cutoff|
|Structured support, iid test maps|.75009|1.52888|1.36967|Shift failure supported|
|Two hinges|.41891|.20143|.04324|Gain supported, .005 not reproduced|
|Three hinges|.34912|.10909|.01548|Gain supported|
|Sine, frequency uniform [1,4]|1.09390|1.00771|.41433|Gain supported, .14 not reproduced|
|Six hinges|.38928|.13231|.05037|Exact fit fails, blanket failure beyond four unsupported|
|Independent Gaussian curve labels|1.20740|1.46927|1.07900|Constant selected five times|

No spurious filter win. With 20 seeds each, iid maps at n=5 and 10 tied baseline at .62333 and .80578. With only four support samples per map, seed 16 at n=8 picked row7 and lost .80358 vs .74625. This deliberately weak support violates the plentiful-data premise but illustrates selection risk. Pure curve noise **does** beat the line as reported. Estimating just an intercept reduces variance. The known zero mean would be optimal for squared loss. This is distinct from the field's structureless filter control.

**Supported** for degradation with increasing random subspace dimension. At dimensions 6/7/8/9/12/16 P14 scored 0/.05588/.36358/.56235/.69929/.77559 against .76449/.75123/.75255/.75821/.73140/.75003. Matching support and visible structure are sensible assumptions. Neither guarantees recovery.

## Style and revisions

Simplicity 1, one clear idea 2, builds on canon 2, imported insight 2, honesty and controls 1. **8/10**. Rehearsing the few-shot fit is clear, and empirical Bayes from statistics actually wins all five dimension-seven selections. Many tuning choices lack ablations. Named failures and noise results deserve credit, with a deduction for the incorrect failure diagnosis and missing stress recipes.

Recompute symmetry inside each fold, include span7, key caches on all support, and compare against a fixed ridge hinge and a full-span refit. Publish seeds and noise placement. Narrow the theorem discussion and separate filter controls from curve shrinkage.

## Reproduction appendix

Run this block from field root. Each script runs in a fresh process. The solver substitution is in memory only.

```sh
export PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1
uv run -q --with numpy --with scipy python - <<'PY'
import numpy as np, tasks as T
from papers.P14 import method as p
from canon.baseline import method as b
from collections import Counter
def run(kind,n=8,count=5):
 scores=[]; choices=[]; ranks=[]
 for seed in range(201,201+count):
  g=np.random.default_rng(seed); F='filters'
  if isinstance(kind,str) and kind.startswith('c'):
   F='curves'; k=kind[1:]
   def curve():
    if k=='noise':return lambda x:g.normal(size=len(x))
    if k=='sin':
     a,b1,c=g.uniform(.5,2),g.uniform(1,4),g.uniform(-np.pi,np.pi)
     return lambda x:a*np.sin(b1*x+c)
    return T._curves(g,int(k))()
   def pts(f,m):
    x=g.uniform(-2,2,m) if m!=200 else np.linspace(-2,2,m)
    return x[:,None],f(x)[:,None]
   S=[pts(curve(),64) for i in range(8)]
   E=[(*pts(f,12),*pts(f,200)) for f in [curve() for i in range(12)]]
  else:
   Q=np.eye(n)[g.permutation(n)]
   if kind=='rot':Q=np.linalg.qr(g.normal(size=(n,n)))[0]
   if kind=='signed':Q*=g.choice([-1,1],n)
   def make():return Q.T@T.circulant(n,{i:g.normal() for i in (-1,0,1)})@Q
   if kind=='noisy':make,_=T._filters(g)
   if kind=='row':
    V=g.normal(size=(2,n));make=lambda:g.normal(size=(n,2))@V
   if kind=='iid':make=lambda:g.normal(size=(n,n))
   if type(kind)==int:
    B=g.normal(size=(kind,n,n));make=lambda:np.einsum('i,ijk->jk',g.normal(size=kind),B)
   S,E=T._linear_tasks(make,n,g,8,12,2)
   if type(kind)==int:ranks.extend(np.linalg.matrix_rank(np.stack([(x@w.T).ravel() for w in B],1)) for x,*_ in E)
   if kind=='shift':_,E=T._linear_tasks(lambda:g.normal(size=(n,n)),n,g,8,12,2)
   if kind=='noisy':
    noise=lambda y:y+g.normal(0,.5,y.shape)
    S=[(x,noise(y)) for x,y in S];E=[(x,noise(y),t,noise(u)) for x,y,t,u in E]
  p._cache.clear();p.sym._cache.clear()
  scores.append([np.mean([T.error(F,m.solve(F,S,x,y)(t),u) for x,y,t,u in E]) for m in ([b,p.sym,p] if n<=8 else [b,p])])
  val=next(iter(p._cache.values()));choices.append(val[1 if F=='filters' else 0])
 print(kind,n,np.mean(scores,axis=0).round(5),Counter(choices),min(ranks or [-1]),flush=True)
for k in ['cnoise','c2','c3','csin','c6','rot','signed','row','noisy','iid',6,7,8,9,12,16,'shift']:run(k)
for n in (5,10):run('perm',n);run('iid',n,20)
PY
uv run -q --with numpy --with scipy python - <<'PY'
import tasks as T,numpy as np,inspect
from papers.P14 import method as p
S,E=T.build('curves',seed=1002)
for i,(x,y,t,u) in enumerate(E):
 f=p.sym.solve('curves',S,x,y)
 if T.error('curves',f(t),u)>1:
  v=inspect.getclosurevars(f).nonlocals;print(i,v,x.min(),x.max(),y.ptp() if hasattr(y,'ptp') else np.ptp(y))
  h=np.maximum(v['s']*(x-v['t']),0);print(h.min(),h.max(),np.count_nonzero(h))
  A=np.c_[h,np.ones(len(x))]
  for r in [0,1e-8]:
   w=np.linalg.lstsq(A,y,rcond=None)[0] if not r else np.linalg.solve(A.T@A+r*np.eye(2),A.T@y)
   print(w.ravel(),T.error('curves',np.c_[np.maximum(v['s']*(t-v['t']),0),np.ones(len(t))]@w,u))
  print('p14',T.error('curves',p.solve('curves',S,x,y)(t),u),p._cache.popitem()[1])
S,E=T.build('filters',seed=1002)
print(p._filters_select(S,2,np.random.default_rng(0))[1:])
B=np.zeros((8,8,8));B[:,0,:]=np.eye(8)
print('rank',np.linalg.matrix_rank(np.stack([(E[0][0]@w.T).ravel() for w in B],1)))
for seed in range(1000,1006):
 S,E=T.build('curves',seed=seed)
 print(seed, np.mean([T.error('curves',p.solve('curves',S,x,y)(t),u) for x,y,t,u in E]),p._cache.popitem()[1])
PY
uv run -q --with numpy --with scipy python - <<'PY'
import tasks as T,numpy as np,inspect
from papers.P14 import method as p
S,E=T.build('curves',seed=1002);x,y,t,u=E[7]
for r in (1e-8,0):
 if not r:
  def sse(x,y,K,Sg,lin):
   A=[p._design(x,k,s,lin) for k,s in zip(K,Sg)]
   w=np.array([np.linalg.lstsq(a,y,rcond=None)[0] for a in A])
   return ((np.array(A)@w[...,None])[:,:,0]-y).__pow__(2).sum(1),w
  p._batched_sse=sse
 model=p._fit_spline(x[:,0],y[:,0],1,False,np.linspace(np.min([a for a,b in S]),np.max([a for a,b in S]),81))
 print(model,T.error('curves',p._spline_predict(model,False)(t[:,0]),u))
for seed in range(1000,1003):
 S,E=T.build('curves',seed=seed)
 print(seed,np.mean([T.error('curves',p.sym.solve('curves',S,x,y)(t),u) for x,y,t,u in E]))
g=np.random.default_rng(202)
for d in [7,8]:
 B=g.normal(size=(d,8,8));S,E=T._linear_tasks(lambda:np.einsum('i,ijk->jk',g.normal(size=d),B),8,g,8,12,2)
 A=np.linalg.svd(p._maps(S).reshape(8,-1),full_matrices=False)[2][:d].reshape(-1,8,8)
 print('span',d,np.mean([T.error('filters',t@p._fit_subspace(A,x,y).T,u) for x,y,t,u in E]))
PY
uv run -q --with numpy --with scipy python - <<'PY'
import tasks as T,numpy as np
from papers.P14 import method as p
from canon.baseline import method as b
for seed in range(200):
 g=np.random.default_rng(seed);S,E=T._linear_tasks(lambda:g.normal(size=(8,8)),8,g,8,12,2,4)
 p._cache.clear();p.solve('filters',S,*E[0][:2])
 name=next(iter(p._cache.values()))[1]
 if name!='dense':
  print(seed,name,[np.mean([T.error('filters',m.solve('filters',S,x,y)(t),u) for x,y,t,u in E]) for m in (b,p)]);break
PY
```
