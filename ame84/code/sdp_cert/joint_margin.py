"""Joint level-3 margin SDP: maximize t with all blocks >= t*I (same formulation as joint_fast)."""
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
    y=cp.Variable(N); t=cp.Variable()
    cons=[As@y==bs]; blocks=[]
    for (nT,nS,nG) in block_types(n,d):
        poly=block_poly(n,nT,nS,nG,d); dim,F=map_of(poly,ms)
        E=cp.reshape(F@y,(dim,dim),order='C')
        Es=(E+E.T)/2
        cons.append(Es - t*np.eye(dim) >> 0)
        blocks.append(((nT,nS,nG),dim,F))
    prob=cp.Problem(cp.Maximize(t),cons)
    prob.solve(solver=getattr(cp,solver),verbose=False)
    print("status:",prob.status,f"({time.time()-t0:.1f}s)")
    if y.value is not None:
        print("joint t* =",t.value)
        print("eq residual =",np.abs(As@y.value-bs).max())
        for key,dim,F in blocks:
            M=(F@y.value).reshape(dim,dim)
            ev=np.linalg.eigvalsh((M+M.T)/2)
            print(f"  block {key} dim {dim}: min eig {ev.min(): .4e}  max eig {ev.max():.4e}")
    else:
        print("no primal solution (t.value =",t.value,")")

if __name__=='__main__':
    n=int(sys.argv[1]); d=int(sys.argv[2]); solver=sys.argv[3] if len(sys.argv)>3 else 'SCS'
    run(n,d,solver)
