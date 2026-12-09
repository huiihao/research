"""
Scaled joint level-3 margin SDP for (n,d):
maximize t s.t. E_b(y)/s_b - t I >= 0 for all blocks, A y = b,
where s_b = max(||F_b y_p||_F, eps) is a per-block normalization at the
least-squares particular solution y_p.  t=0 feasibility is scale-invariant;
scaling makes the margin dimensionless and the SDP well conditioned.
"""
import numpy as np, cvxpy as cp, sys, time
sys.path.insert(0,'.')
from level3_linear import build, monomials
from screen import single_party_rows, independent_rows, block_poly, map_of
from joint_level3 import block_types

def run(n,d,solver='CLARABEL'):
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
    yp=np.linalg.lstsq(As,bs,rcond=None)[0]
    y=cp.Variable(N); t=cp.Variable(); cons=[As@y==bs]; blocks=[]
    for (nT,nS,nG) in block_types(n,d):
        poly=block_poly(n,nT,nS,nG,d); dim,F=map_of(poly,ms)
        ref=(F@yp).reshape(dim,dim)
        sb=max(np.linalg.norm(ref),1e-12)
        E=cp.reshape(F@y,(dim,dim),order='C')
        cons.append(((E+E.T)/2)/sb - t*np.eye(dim) >> 0)
        blocks.append(((nT,nS,nG),dim,F,sb))
    prob=cp.Problem(cp.Maximize(t),cons)
    if solver=='SCS':
        prob.solve(solver=cp.SCS, verbose=False, eps=1e-9, max_iters=200000)
    else:
        prob.solve(solver=getattr(cp,solver),verbose=False)
    print("status:",prob.status,f"({time.time()-t0:.1f}s)",flush=True)
    if y.value is not None:
        print("scaled joint t* =",t.value,flush=True)
        print("eq residual =",np.abs(As@y.value-bs).max(),flush=True)
        for key,dim,F,sb in blocks:
            M=(F@y.value).reshape(dim,dim); ev=np.linalg.eigvalsh((M+M.T)/2)
            print(f"  block {key} dim {dim} scale {sb:.3e}: min_eig/scale {ev.min()/sb: .3e}  max_eig/scale {ev.max()/sb:.3e}",flush=True)
    else:
        print("no primal solution; t.value =",t.value,flush=True)

if __name__=='__main__':
    n=int(sys.argv[1]); d=int(sys.argv[2]); solver=sys.argv[3] if len(sys.argv)>3 else 'CLARABEL'
    run(n,d,solver)
