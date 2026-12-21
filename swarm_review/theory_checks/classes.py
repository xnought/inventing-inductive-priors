# Merge the toy grammar's polynomial classes by FUNCTION CLASS (image of the parameter map),
# using Zariski closure of the coefficient image (implicitization) + generic Jacobian rank.
import sys; sys.path.insert(0, "/Users/donny/research/inventing-inductive-priors")
import sympy as sp, toy_symbolic as T
x,w,b=T.x,T.w,T.b
C=sp.symbols("c0:4")
progs=[(n,f) for n,f in T.programs() if f is not None]
polys={}
for n,f in progs: polys.setdefault(sp.srepr(f),(f,[]))[1].append(n)
print("distinct polynomials (no reparam merging):",len(polys))
cls={}
for key,(f,ns) in polys.items():
    co=sp.Poly(f,x).all_coeffs()[::-1]; co+= [0]*(4-len(co))
    J=sp.Matrix(co).jacobian([w,b]); r=J.rank()
    G=sp.groebner([C[i]-co[i] for i in range(4)],w,b,*C,order="lex")
    imp=tuple(sorted(sp.sstr(g) for g in G.exprs if not g.has(w) and not g.has(b)))
    cls.setdefault((r,imp),[]).append((f,len(ns)))
print("distinct Zariski-closed function classes:",len(cls))
for (r,imp),fs in sorted(cls.items(),key=lambda t:-t[0][0]):
    print(f"dim {r}  closure {imp}  <- {len(fs)} polys, {sum(k for _,k in fs)} progs; e.g. {[sp.sstr(f) for f,_ in fs[:4]]}")
