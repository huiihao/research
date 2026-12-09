"""
Level-3 per-block screen for AME(n,d), correct for d=2 (sign irrep absent).

For each requested block type (nT,nS,nG), solve
    max t  s.t.  A c = b  (level-3 linear constraints)  and  M_b(c) >= t I,
where M_b(c) = sum_m c_m [x^m] P_T^nT P_G^nG P_S^nS is the S3-Schur-Weyl block.
For d=2, irreps with ell(lambda)>2 (the sign rep) do not occur; skip nG>0 blocks
and the sign block of the single-party rectangle constraint.
Constraint normalization: c = D^{-3} y, D=d^n; equations row-equilibrated;
M' = F y >= t' I with t = D^{-3} t' (sign of t* is invariant).
"""
import numpy as np
import scipy.sparse as sp
import cvxpy as cp
import sys
sys.path.insert(0, '.')
from level3_linear import build as build_linear, monomials, CYC

def perms():
    return [(0,1,2),(1,0,2),(2,1,0),(0,2,1),(2,0,1),(1,2,0)]
def sign_of(p):
    inv = sum(1 for i in range(3) for j in range(i+1,3) if p[i]>p[j]); return (-1)**inv
def std_rep():
    u1=np.array([1,-1,0])/np.sqrt(2); u2=np.array([1,1,-2])/np.sqrt(6); U=np.column_stack([u1,u2])
    reps={}
    for i,p in enumerate(perms()):
        P=np.zeros((3,3))
        for a in range(3): P[p[a],a]=1.0
        reps[i]=U.T@P@U
    return reps
def one(j): return tuple(1 if i==j else 0 for i in range(6))
def matmul_poly(p,q,n):
    r={}
    for e1,v1 in p.items():
        for e2,v2 in q.items():
            e=tuple(a+b for a,b in zip(e1,e2))
            if sum(e)<=n:
                prod=np.kron(v1,v2); r[e]=r.get(e,0)+prod
    return r
def poly_pow(p,m,n):
    r={tuple([0]*6):np.array([[1.0]])}
    for _ in range(m): r=matmul_poly(r,p,n)
    return r
def block_poly(n,nT,nS,nG,d=4):
    reps=std_rep()
    P_T={one(j):np.array([[1.0]]) for j in range(6)}
    P_G={one(j):np.array([[float(sign_of(perms()[j]))]]) for j in range(6)}
    P_S={one(j):reps[j] for j in range(6)}
    poly=matmul_poly(matmul_poly(poly_pow(P_T,nT,n), poly_pow(P_G,nG,n), n), poly_pow(P_S,nS,n), n)
    return {m:v for m,v in poly.items() if sum(m)==n}
def map_of(poly,ms):
    idx={m:i for i,m in enumerate(ms)}; N=len(ms)
    dim=list(poly.values())[0].shape[0]
    rows=[];cols=[];vals=[]
    for m,mat in poly.items():
        j=idx[m]
        for a in range(dim):
            for b in range(dim):
                if mat[a,b]!=0.0:
                    rows.append(a*dim+b); cols.append(j); vals.append(mat[a,b])
    return dim, sp.csr_matrix((vals,(rows,cols)),shape=(dim*dim,N))

def single_party_rows(n,d):
    """Valid for d>=3 includes sign block; d=2 excludes it."""
    reps=std_rep(); ms=monomials(n); idx={m:i for i,m in enumerate(ms)}; N=len(ms)
    Hpow=poly_pow({one(j):np.array([[float(d**CYC[j])]]) for j in range(6)}, n-1, n)
    blocks=[]
    blocks.append(('triv', {one(j):np.array([[1.0]]) for j in range(6)}, 1.0/d**3))
    if d>=3:
        blocks.append(('sign', {one(j):np.array([[float(sign_of(perms()[j]))]]) for j in range(6)}, 1.0/d**3))
    blocks.append(('std', {one(j):reps[j] for j in range(6)}, None))
    rows=[];rhs=[]
    for name,P,val in blocks:
        poly=matmul_poly(P,Hpow,n); poly={m:v for m,v in poly.items() if sum(m)==n}
        dim=list(poly.values())[0].shape[0]
        target=np.eye(dim)/d**3
        for a in range(dim):
            for b in range(dim):
                row=np.zeros(N)
                for m,mat in poly.items(): row[idx[m]]=mat[a,b]
                rows.append(row); rhs.append(target[a,b])
    return np.array(rows), np.array(rhs)

def independent_rows(A,b,tol=1e-9):
    # select independent rows via QR pivoting
    from scipy.linalg import qr
    Q,R,piv=qr(A.T, pivoting=True, mode='economic')
    r=np.linalg.matrix_rank(A, tol=tol)
    sel=piv[:r]
    return A[sel], b[sel], r

def screen(n,d,block_list,time_limit=600,solver='SCS'):
    A0,b0,ms=build_linear(n,d)
    R,r = single_party_rows(n,d)
    A=np.vstack([A0,R]); b=np.concatenate([b0,r])
    A,b,rank = independent_rows(A,b)
    N=len(ms)
    D3=d**(3*n)
    rmax=np.abs(A).max(axis=1); rmax[rmax==0]=1
    As=A/rmax[:,None]; bs=D3*b/rmax
    print(f"n={n} d={d}: vars={N}, independent linear eqs={rank}")
    out=[]
    for (nT,nS,nG) in block_list:
        poly=block_poly(n,nT,nS,nG,d)
        dim,F=map_of(poly,ms)
        c=cp.Variable(N); t=cp.Variable()
        M=cp.Variable((dim,dim),symmetric=True)
        cons=[As@c==bs, cp.vec(M,order='C')==F@c, M >> t*np.eye(dim)]
        prob=cp.Problem(cp.Maximize(t),cons)
        try:
            prob.solve(solver=getattr(cp,solver), verbose=False)
            status=prob.status; tv=t.value
            # residuals
            eqres=np.abs(As@c.value-bs).max() if c.value is not None else np.nan
            mapres=np.abs(F@c.value-cp.vec(M.value,order='C').value).max() if M.value is not None else np.nan
            mineig=np.linalg.eigvalsh((M.value+M.value.T)/2).min() if M.value is not None else np.nan
        except Exception as e:
            status='ERR '+str(e)[:80]; tv=None; eqres=mapres=mineig=np.nan
        print(f"  block (nT,nS,nG)=({nT},{nS},{nG}) dim={dim}: status={status}  "
              f"t*={tv if tv is None else f'{tv:.4e}'}  "
              f"t*D^3={tv*D3 if tv is not None else float('nan'):.4e}  "
              f"min_eig(M)={mineig:.3e} eqres={eqres:.1e} mapres={mapres:.1e}")
        out.append(((nT,nS,nG),dim,status,tv,mineig))
    return out

if __name__=='__main__':
    n=int(sys.argv[1]); d=int(sys.argv[2])
    solver=sys.argv[3] if len(sys.argv)>3 else 'SCS'
    # large blocks with positive multiplicity
    blocks=[]
    for nS in range(5,n+1):
        nG=0
        nT=n-nS-nG
        if d==2:
            # only nG=0 (one per nS)
            blocks.append((nT,nS,0))
        else:
            for nT in range(0,n-nS+1):
                blocks.append((nT,nS,n-nS-nT))
    print("blocks:",blocks)
    screen(n,d,blocks,solver=solver)
