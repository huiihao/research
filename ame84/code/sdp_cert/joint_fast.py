"""
Fast joint level-3 SDP: no matrix variables and no vec equalities.
Variables y (monomial coefficients c=D^{-3}y); linear equalities = level-3
constraints + inversion symmetry, reduced to independent rows and row-equilibrated.
For each Schur-Weyl block: E_b(y)=reshape(F_b y) and constraint E_b >> 0 directly.
"""
import numpy as np, cvxpy as cp, sys, time
sys.path.insert(0,'.')
from level3_linear import build, monomials
from screen import single_party_rows, independent_rows, block_poly, map_of
from joint_level3 import block_types

def run(n,d,solver='SCS'):
    t0=time.time()
    A0,b0,ms=build(n,d); R,r=single_party_rows(n,d)
    A=np.vstack([A0,R]); b=np.concatenate([b0,r])
    N=len(ms); idx={m:i for i,m in enumerate(ms)}
    sym=[]
    for m in ms:
        mi=(m[0],m[1],m[2],m[3],m[5],m[4])
        if m<mi:
            row=np.zeros(N); row[idx[m]]=1; row[idx[mi]]=-1; sym.append(row)
    S=np.array(sym) if sym else np.zeros((0,N))
    Aall=np.vstack([A,S]); ball=np.concatenate([b,np.zeros(len(S))])
    A,b,rank=independent_rows(Aall,ball)
    D3=d**(3*n); rmax=np.abs(A).max(axis=1); rmax[rmax==0]=1
    As=A/rmax[:,None]; bs=D3*b/rmax
    y=cp.Variable(N); cons=[As@y==bs]
    types=block_types(n,d)
    print(f"n={n} d={d}: vars={N}, eqs={rank}, blocks={len(types)}, PSD scalars={sum(4**t[1] for t in types)}",flush=True)
    for (nT,nS,nG) in types:
        poly=block_poly(n,nT,nS,nG,d); dim,F=map_of(poly,ms)
        E=cp.reshape(F@y,(dim,dim),order='C')
        cons.append((E+E.T)/2 >> 0)
        print(f"  block {(nT,nS,nG)} dim {dim} built at {time.time()-t0:.1f}s",flush=True)
    prob=cp.Problem(cp.Minimize(0),cons)
    print("solving...",flush=True)
    prob.solve(solver=getattr(cp,solver),verbose=False)
    print("status:",prob.status,f"({time.time()-t0:.1f}s)",flush=True)
    if y.value is not None:
        res=np.abs(As@y.value-bs).max()
        print("eq residual:",f"{res:.2e}",flush=True)
    return prob.status

if __name__=='__main__':
    n=int(sys.argv[1]); d=int(sys.argv[2]); solver=sys.argv[3] if len(sys.argv)>3 else 'SCS'
    run(n,d,solver)
