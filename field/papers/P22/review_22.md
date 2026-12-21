# P22 referee report

**Accept with fixes.** The learned table solves eight changed layouts and retains public performance. Correct the fixed-query ablation and qualify the alignment claim. Neither correction weakens the main result. The editor's existing paper-local coarse JSON shows recall H1/H2 0/0, filter H5 .75 and curves H1 .05, matching P14 on the latter two, behind P13 on curves H1. I did no hidden evaluation.

## Public evidence

**Supported.** From field root I used the installed uv environment with NumPy and SciPy. The default uv cache lock failed and escalation requests failed. Calling the public replicator directly avoids overwriting the submission's JSON.

```sh
P=~/.cache/uv/archive-v0/0KZysTpvod1Nhkst/bin/python
"$P" -B -c 'import replicate as r; print(r.evaluate("papers/P22",False,6))'
# All three returned ERROR sandbox-exec: sandbox_apply: Operation not permitted
cat papers/P22/replication.json
# filters 0, recall 0, curves .0022
sed -n '/^```python$/,/^```$/p' papers/P22/review_22.md | sed '1d;$d' | "$P" -B
```

The appendix directly runs the same public generator, solver and scorer. Filters and recall round to zero for each seed 1000–1005. Curves returned 0/.0065/0/0/0/.0030, mean .002177 on the first three and .001596 overall. Numerical replication succeeded. Independent sandbox execution remains unchecked.

## Role tests and deletions

**Supported** for all main table entries, including five canon failures, and the named failure on jitter. I ran `"$P" -B papers/P22/dev/stress.py` and the same command with `ablate`. Seeds 1000–1009, six tasks each. Output in paper order, with public first and counterfactual last.

```text
baseline    .66 .66 .66 .66 .66 .75 .82 .66 .66 .66 .66
symmetry    .00 .00 1   .97 .91 .00 .00 .77 .47 .49 .67
full        .00 .00 .00 .00 .00 .00 .00 .00 .00 .50 .66
last arm    .00 .00 .88 .00 .00 .00 .00 .50 .00 .50 .66
one offset  .00 .00 .00 .00 .00 .00 .00 .41 .46 .51 .66
no support  .00 .00 .00 .00 .00 .00 .04 .00 .03 .53 .66
```

**Supported** for shared-offset and no-support ablations. Support adds little at these sizes. **Unsupported** for the fixed-last interpretation. In dev/stress.py, table_last zeros other tables while retaining their candidates in method.py:44–46. They can win by copying the first unmasked column. Restricting the fit to the last position in the appendix gives 0/.878/**.55239**/0/0/.49978 in ablation order. Replace .50 with .55 for scrambled. Jitter randomizes the distance and introduces distinct filler IDs. A content rule could skip fillers, though necessity of that particular solution is unproved.

**Supported** for no clear counterfactual gain. For random row values over 40 seeds starting at 1000, baseline/P22 means were .65760/.65504 with paired seed standard error .00233 for the difference. Starting at 0 gave .65874/.65539, SE .00276. **Unsupported as exact results** for .6564 vs .6563, the .16 gate penalty and the .644 answer prior. Neither range recovers the quoted pair and `ls papers/P22/dev` plus inspection of stress.py shows no deleted arms or 40-seed recipe. Supply them or remove these figures. Random row values retain multiplicity information, so a mode predictor could legitimately gain here.

## Mechanism and leak audit

I ran `nl -ba papers/P22/method.py`, `diff -u papers/P14/method.py papers/P22/method.py`, and read both canon methods, S13, tasks.py, P14's paper and review.

- **Supported** for counts, query selection and no tuned recall threshold. Lines 23–47 exclude the query itself, normalize equality indicators, multiply and select by in-sample accuracy on same-width support plus training. Ties use first argmax. The query role can be inferred without knowing token IDs. S13 motivates match-and-copy. The IBM Model 2 analogy is useful for positional counts.
- **Unsupported** for exact observed alignment or literal EM equivalence. On public seed 1000, 72/200 rows in support task zero contain multiple copies of the answer. For [1,8,2,8,1] with label 8 the matched key contributes [0,.5,0,.5,0]. This is uniform fractional credit. No posterior update or row normalization of C occurs. **Supported conditionally** for canon as a shift when matches are unique and shifts valid. Canon takes the first match and clips. With no match on [1,8,2,9,3], a +1 table predicts 1 and canon predicts 8.
- **Supported** for verbatim P14 filter and curve functions. Diff changes the header, adds recall and dispatch. Lines 12–18 load only the allowed canon file. Lines 53–132 retain the n≤8 symmetry cutoff to bound enumeration, and 136–223 retain the spline ladder. Seed 0 determines splits only. Lines 227–234 use declared family and shape guards. No generator seed, public scramble, label access at prediction or unexplained external read found. Source inspection supports the no-leak claim within those limits.
- **Unsupported** for “its ablations apply.” P14 reports stress tests without component ablations. Its referee's issues persist. Symmetry sees all support labels before folds, the curve grid sees all support inputs, span stops at m−2, cache keys omit later supports, and curve selection allows an extra .001. These concern internal validation and reuse. P22 makes no new Lean claim and does not repeat P14's erroneous hinge diagnosis or dimension guarantee.

## Independent attempts to break it

Appendix outputs below. Fresh position permutations per seed, changed lengths and vocabularies, 18,000 test rows per recall condition. Moving redraws the layout per batch. IID labels are independent uniform over the whole vocabulary.

|Recall|Baseline|Canon|P22|
|---|---:|---:|---:|
|L3 scrambled|.55256|.65156|0|
|L9 scrambled|.84183|.88689|0|
|L5 overlapping key/value IDs|.79322|.81956|0|
|L5 separate query vocabulary|.71650|.87611|.78306|
|L5 moving|.72122|.88683|.87567|
|L5 IID|.94922|.95128|.95033|

**Supported** for fixed-layout transfer and failure with disjoint query tokens in this test. Failure means loss of reliable retrieval, not impossibility of incidental correct copies. Changing layouts can lose badly to baseline. No spurious IID win. On rescrambled circulant filters at sizes 5/10 baseline scored .60116/.80370 and P22 zero. Independent Gaussian maps tied exactly to five places at .60047/.81014.

## Style and revisions

Simplicity 2, one clear idea 2, builds on canon 2, imported insight 2, honesty and controls 1. **9/10** for the recall contribution. The controls expose a real loss, but one arm is mislabeled and deleted comparisons lack recipes. Fix those, describe fractional alignment, and distinguish inherited limitations. Test larger lengths against the 30-row arm to locate where support becomes essential. Trim prose to leave room for tables under the word cap (`wc -w` gives 679 raw Markdown fields and 487 excluding table lines).

## Reproduction appendix

```python
import numpy as np, tasks as T
from papers.P22 import method as p
from canon.baseline import method as b
from papers.P22.dev import stress as s
def scores(f,S,E,models):
    return [np.mean([T.error(f,m.solve(f,S,x,y)(t),u) for x,y,t,u in E]) for m in models]
for f in T.FAMILIES:
    a=np.array([scores(f,*T.build(f,seed=i),[p])[0] for i in range(1000,1006)])
    print(f,a.round(4),a[:3].mean(),a.mean())
def last(f,S,x,y):
    q=x.shape[1]-1
    C=p._table(np.vstack([x]+[a for a,_ in S]),np.concatenate([y]+[a for _,a in S]),q)
    return lambda t:p._predict(t,q,C)
for v in ['public','qfirst','scrambled','flip','long','jitter']:
    print(v,s.score(last,v))
for L,kind in [(3,'perm'),(9,'perm'),(5,'overlap'),(5,'disjoint'),(5,'iid'),(5,'moving')]:
    out=[]
    for i in range(31,41):
        g=np.random.default_rng(i)
        K,U=2*L,2*L
        perm=g.permutation(2*L+1)
        def data(m):
            x,y=T._recall_data(g,m,L,K,U,g.permutation(K),g.permutation(U))
            if kind=='overlap': x[:,1:-1:2]-=K; y-=K
            if kind=='disjoint': x[:,-1]+=K+U
            if kind=='iid': y=g.integers(0,K+U,m)
            return x[:,g.permutation(2*L+1) if kind=='moving' else perm],y
        S=[data(200) for _ in range(4)]
        E=[(*data(30),*data(300)) for _ in range(6)]
        out.append(scores('recall',S,E,[b,p.sym,p]))
    print(L,kind,np.mean(out,0).round(5))
for n in [5,10]:
    for kind in ['perm','iid']:
        out=[]
        for i in range(31,36):
            g=np.random.default_rng(i)
            Q=np.eye(n)[g.permutation(n)]
            def make():
                if kind=='iid': return g.normal(size=(n,n))
                return Q.T@T.circulant(n,{j:g.normal() for j in (-1,0,1)})@Q
            out.append(scores('filters',*T._linear_tasks(make,n,g,8,12,2),[b,p]))
        print(n,kind,np.mean(out,0).round(5))
S,E=T.build('recall',seed=1000)
x,y=S[0]
print('ambiguous',np.sum((x==y[:,None]).sum(1)>1))
print(p._table(np.array([[1,8,2,8,1]]),np.array([8]),4)[0])
for start in [0,1000]:
    a=np.array([scores('recall',*s.build('counterfactual',i),[b,p]) for i in range(start,start+40)])
    print(start,a.mean(0),np.diff(a).std(ddof=1)/np.sqrt(40))
x=np.array([[1,8,1,9,1]])
C=np.eye(5,k=1)
print('shift',p._predict(x,4,C),p.sym.solve('recall',[],x,np.array([8]))(x))
x=np.array([[1,8,2,9,3]])
print('absent',p._predict(x,4,C),p.sym.solve('recall',[],x,np.array([8]))(x))
```
