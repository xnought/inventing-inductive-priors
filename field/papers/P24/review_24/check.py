import sys
sys.path.insert(0,'papers/P24/dev')
from stress import build, score, P24 as p, BASE as b,T,np
from collections import defaultdict
for kind,n,m in [('perm',5,8),('perm',11,8),('iid',11,8),('scaled',8,8),('sparse',8,2),('blocks',8,8),('blocks',34,8),('generic',8,16),('iid',8,1)]:
    vals=[]
    for sd in range(410,415):
        g=np.random.default_rng(sd)
        Q=np.eye(n)[g.permutation(n)]
        if kind=='perm': make=lambda:Q.T@T.circulant(n,{o:g.normal() for o in (-1,0,1)})@Q
        if kind=='iid': make=lambda:g.normal(size=(n,n))
        if kind=='scaled': make=lambda:np.eye(n)[g.permutation(n)]*g.normal(size=n)
        if kind=='sparse': make=lambda:g.normal(size=(n,n))*(g.random((n,n))<.25)
        if kind=='blocks':
            U,V=[np.linalg.qr(g.normal(size=(n,n)))[0] for _ in range(2)]
            make=lambda:U@(g.normal(size=(n,n))*np.kron(np.eye(n//2),np.ones((2,2))))@V.T
        if kind=='generic':
            B=g.normal(size=(16,n,n))
            make=lambda:np.einsum('i,ijk->jk',g.normal(size=16),B)
        S,E=T._linear_tasks(make,n,g,m,12,2,max(32,2*n))
        try:
            vals.append([score(a,'filters',S,E) for a in (b,p)])
        except ValueError as e:
            print(kind,n,m,e); break
        if kind=='generic':
            A=p._orth(p._maps(S).reshape(m,-1))
            print('generic span min rank',min(p._lstsq_basis(A,x,y)[1] for x,y,*_ in E))
    if vals: print(kind,n,m,np.round(np.mean(vals,0),6),p._cache['last'])
for kind in ['firstrow','row2','block44','iid','dim8']:
    f,S,E=build(kind,201)
    M=p._maps(S)
    print(kind,[(k,p._prior(k,M)[0],p._prior(k,M)[2](*E[0][:2])[1],p._certified(k,M)) for k in p.PRIORS])
orig=p._certified
p._certified=lambda k,M:False
for kind in ['iid','row2','block44','dim8','dim7']:
    p._cache.clear()
    print('data only',kind,np.mean([score(p,*build(kind,sd)) for sd in range(201,206)]))
p._certified=orig
p._cache.clear()
v=defaultdict(list)
for sd in range(201,206):
    f,S,E=build('c_k2',sd)
    for x,y,t,u in E:
        err=T.error(f,p.solve(f,S,x,y)(t),u)
        v[p._cache['last'][1][0]>0].append(err)
print('null>0, count, error',[(k,len(a),np.mean(a)) for k,a in v.items()])
S,E=T.build('filters',seed=1002)
x,y,t,u=E[0]
print('target noise only',score(p,'filters',S,[(x,y+np.random.default_rng(2).normal(0,.01,y.shape),t,u)]),p._cache['last'])
S,E=T.build('curves',seed=1002)
print('hinge7',score(p,'curves',S,[E[7]]),p._cache['last'])
g=np.random.default_rng(11)
X=g.normal(size=(2,8))
B=np.zeros((2,8,8)); B[:,0,:2]=np.eye(2)
print('shared output restricted rank',p._lstsq_basis(B.reshape(2,-1),X,np.ones_like(X))[1])
vals=[]
for sd in range(201,204):
    g=np.random.default_rng(sd)
    U,V=[np.linalg.qr(g.normal(size=(8,8)))[0] for _ in range(2)]
    S,E=T._linear_tasks(lambda:U@(g.normal(size=(8,8))*np.kron(np.eye(4),np.ones((2,2))))@V.T,8,g,8,12,2)
    vals.append([score(a,'filters',S,E) for a in (b,p)])
print('blocks2 extra',np.mean(vals,0))
