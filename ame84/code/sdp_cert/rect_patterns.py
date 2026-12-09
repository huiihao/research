"""
Add the smallest genuinely new 3-copy rectangle marginals to the (7,2) relaxation:
patterns A:[n]->2^{{1,2,3}} with all three T_i nonempty (T_i={p: i in A_p}),
beyond the all-same single-party one already included.
Here: (a) three distinct singleton parties; (b) two parties share one copy.
Kept dimension d^3 = 8 (d=2); constraint marginal = I/d^{sum|A_p|}.
Then check linear consistency and, if consistent, solve the joint level-3 SDP
with these extra linear constraints and all 8 PSD blocks.
"""
import numpy as np, itertools, cvxpy as cp, time, sys
from math import comb
sys.path.insert(0,'.')
from level3_linear import build, monomials
from screen import single_party_rows, independent_rows, block_poly, map_of
from joint_level3 import block_types
from screen import perms

def perm_op_3(d,g):
    D=d**3; P=np.zeros((D,D))
    for idx in range(D):
        x=np.unravel_index(idx,[d]*3)
        y=tuple(x[g[j]] for j in range(3))
        P[np.ravel_multi_index(y,[d]*3), idx]=1.0
    return P

def partial_trace_keep(P,d,keep):
    keep=sorted(keep); k=len(keep); tr=[i for i in range(3) if i not in keep]
    conf_k=list(itertools.product(range(d),repeat=k)); idxk={c:i for i,c in enumerate(conf_k)}
    conf_t=list(itertools.product(range(d),repeat=len(tr)))
    M=np.zeros((d**k,d**k))
    for a in conf_k:
        for b in conf_k:
            s=0.0
            for t in conf_t:
                ra=[0]*3; rb=[0]*3
                for pos,i in enumerate(keep): ra[i]=a[pos]; rb[i]=b[pos]
                for pos,i in enumerate(tr): ra[i]=t[pos]; rb[i]=t[pos]
                s+=P[np.ravel_multi_index(ra,[d]*3), np.ravel_multi_index(rb,[d]*3)]
            M[idxk[a],idxk[b]]=s
    return M

def poly_mul_kron(p,q,n):
    r={}
    for e1,v1 in p.items():
        for e2,v2 in q.items():
            e=tuple(a+b for a,b in zip(e1,e2))
            if sum(e)<=n:
                prod=np.kron(v1,v2); r[e]=r.get(e,0)+prod
    return r

def pattern_rows(n,d,A):
    """A: list of n subsets of {1,2,3} (copy indices 0,1,2 kept at each party).
    Returns rows (dim^2 x N) and rhs for marginal = I/d^{sum|A_p|}."""
    ms=monomials(n); N=len(ms); idx={m:i for i,m in enumerate(ms)}
    Pops=[perm_op_3(d,g) for g in perms()]
    # per-party polynomial (matrix coefficients)
    polys=[]
    for p in range(n):
        keep=A[p]; dk=d**len(keep)
        poly={}
        for gi,g in enumerate(perms()):
            m=partial_trace_keep(Pops[gi],d,keep)
            e=tuple(1 if j==gi else 0 for j in range(6))
            poly[e]=m
        polys.append(poly)
    # product over parties
    prod={tuple([0]*6): np.array([[1.0]])}
    for poly in polys:
        prod=poly_mul_kron(prod,poly,n)
    prod={m:v for m,v in prod.items() if sum(m)==n}
    dim=list(prod.values())[0].shape[0]
    total_kept=sum(len(A[p]) for p in range(n))
    target=np.eye(dim)/d**total_kept
    rows=[]; rhs=[]
    for a in range(dim):
        for b in range(dim):
            row=np.zeros(N)
            for m,mat in prod.items(): row[idx[m]]=mat[a,b]
            rows.append(row); rhs.append(target[a,b])
    return np.array(rows), np.array(rhs), dim, total_kept

def main(n,d):
    # patterns: (a) distinct singletons at parties 0,1,2 keeping copies 0,1,2
    A1=[{0},{1},{2}]+[set()]*(n-3)
    # (b) parties 0,1 keep copy 0; party 2 keeps copy 1
    A2=[{0},{0},{1}]+[set()]*(n-3)
    A0=build(n,d)[2]  # monomials
    A0,b0,ms=build(n,d)
    R,r=single_party_rows(n,d)
    extra_rows=[]; extra_rhs=[]
    for name,A in [('distinct',A1),('two-same',A2)]:
        rw,rh,dim,tk=pattern_rows(n,d,A)
        print(f"pattern {name}: kept dim {dim}, total kept copies {tk}, rows {rw.shape}")
        extra_rows.append(rw); extra_rhs.append(rh)
    A=np.vstack([A0,R]+extra_rows); b=np.concatenate([b0,r]+extra_rhs)
    N=len(ms); idx={m:i for i,m in enumerate(ms)}
    sym=[]
    for m in ms:
        mi=(m[0],m[1],m[2],m[3],m[5],m[4])
        if m<mi:
            row=np.zeros(N); row[idx[m]]=1; row[idx[mi]]=-1; sym.append(row)
    S=np.array(sym); Aall=np.vstack([A,S]); ball=np.concatenate([b,np.zeros(len(S))])
    rank=np.linalg.matrix_rank(Aall)
    x=np.linalg.lstsq(Aall,ball,rcond=None)[0]
    res=np.linalg.norm(Aall@x-ball)
    print(f"augmented linear system: eqs {Aall.shape}, rank {rank}, lstsq residual {res:.2e}")
    if res>1e-8:
        print("LINEAR INCONSISTENCY -> level-3 relaxation with these rectangle constraints infeasible")
        return
    # solve joint SDP with augmented constraints
    A,b,rank=independent_rows(Aall,ball)
    D3=d**(3*n); rmax=np.abs(A).max(axis=1); rmax[rmax==0]=1
    As=A/rmax[:,None]; bs=D3*b/rmax
    y=cp.Variable(N); cons=[As@y==bs]
    for (nT,nS,nG) in block_types(n,d):
        poly=block_poly(n,nT,nS,nG,d); dim,F=map_of(poly,ms)
        E=cp.reshape(F@y,(dim,dim),order='C')
        cons.append((E+E.T)/2 >> 0)
    prob=cp.Problem(cp.Minimize(0),cons)
    t0=time.time(); prob.solve(solver=cp.SCS,verbose=False)
    print("joint SDP with rectangle constraints: status",prob.status,f"({time.time()-t0:.1f}s)")
    if y.value is not None:
        print("eq residual",np.abs(As@y.value-bs).max())

if __name__=='__main__':
    main(7,2)
