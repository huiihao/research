"""
Joint level-3 SDP (level-2.5) feasibility for AME(n,d):
variables c (S_n-invariant, N monomials), substitution c=D^{-3} y, row-equilibrated
level-3 linear constraints (pair marginal = Gamma_2*, 3-cycle moments both orientations,
single-party rectangle; present irreps only: for d=2 the sign rep is absent),
and PSD on ALL Schur-Weyl blocks M_b(y) >= 0.
This is a relaxation of the full level-3 SDP (rectangle marginals only partially encoded),
so infeasibility is a rigorous proof of nonexistence.
"""
import numpy as np, scipy.sparse as sp, cvxpy as cp, sys
sys.path.insert(0,'.')
from level3_linear import build as build_linear, monomials
from screen import single_party_rows, independent_rows, block_poly, map_of

def block_types(n,d):
    """all (nT,nS,nG) with nT+nS+nG=n and positive Schur-Weyl multiplicity"""
    out=[]
    for nT in range(n+1):
        for nS in range(n+1-nT):
            nG=n-nT-nS
            # Specht dims: triv 1, std 2, sign 1; multiplicity of sign is dim S_(1,1,1)(C^d)
            # sign appears iff d>=3; std and triv always.
            if nG>0 and d<3: continue
            out.append((nT,nS,nG))
    return out

def run(n,d,solver='SCS',time_limit=None,verbose=True):
    A0,b0,ms=build_linear(n,d)
    R,r=single_party_rows(n,d)
    A=np.vstack([A0,R]); b=np.concatenate([b0,r])
    A,b,rank=independent_rows(A,b)
    N=len(ms); D3=d**(3*n)
    rmax=np.abs(A).max(axis=1); rmax[rmax==0]=1
    As=A/rmax[:,None]; bs=D3*b/rmax
    types=block_types(n,d)
    if verbose:
        tot=sum(2**(t[1])**2 for t in types)
        print(f"n={n} d={d}: vars={N}, independent eqs={rank}, blocks={len(types)}, PSD scalars={tot}")
    y=cp.Variable(N)
    cons=[As@y==bs]
    Ms=[]
    for (nT,nS,nG) in types:
        poly=block_poly(n,nT,nS,nG,d)
        dim,F=map_of(poly,ms)
        M=cp.Variable((dim,dim),symmetric=True)
        cons += [M>>0, cp.vec(M,order='C')==F@y]
        Ms.append(((nT,nS,nG),M,dim))
    prob=cp.Problem(cp.Minimize(0),cons)
    try:
        prob.solve(solver=getattr(cp,solver), verbose=False)
        status=prob.status
    except Exception as e:
        print("solver error:",str(e)[:200]); return None
    if verbose:
        print("  status:",status)
        if y.value is not None:
            eqres=np.abs(As@y.value-bs).max()
            mineigs=[]
            for t,M,dim in Ms:
                ev=np.linalg.eigvalsh((M.value+M.value.T)/2)
                mineigs.append((t,dim,ev.min()))
            print("  eq residual:",f"{eqres:.2e}")
            for t,dim,mn in mineigs:
                print(f"    block {t} dim {dim}: min eig {mn: .3e}")
    return status

if __name__=='__main__':
    n=int(sys.argv[1]); d=int(sys.argv[2]); solver=sys.argv[3] if len(sys.argv)>3 else 'SCS'
    run(n,d,solver=solver)
