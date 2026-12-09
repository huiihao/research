"""Variational projection search: AME(8,7) Reed-Solomon code state onto
eight local 4-dimensional subspaces.

The extended RS code [8,4,5]_7: codewords (f(0),...,f(6), lead(f)) for
f(x)=a0+a1 x+a2 x^2+a3 x^3 over F_7.  |psi> = (1/sqrt(2401)) sum_c |c> is
AME(8,7).  For 4-dim subspaces S_i with projectors Pi_i, the projected state
is AME(8,4) iff p=<psi|(x)Pi_i|psi> = (4/7)^4 = 0.10663 (the maximum possible).
We maximize p over the eight Grassmannians with gradient ascent.
"""
import numpy as np, itertools, time, sys
import torch
torch.manual_seed(0)
t0=time.time()
# ---- code ----
q=7
def f_eval(a,x):
    return (a[0]+a[1]*x+a[2]*x*x+a[3]*x*x*x)%q
pts=list(range(q))
C=[]
for a in itertools.product(range(q),repeat=4):
    cw=[f_eval(a,x) for x in pts]+[a[3]]
    C.append(cw)
C=np.array(C,dtype=np.int64)
print('codewords',C.shape,flush=True)
N=C.shape[0]
# pair index tensors
C1=np.repeat(C,N,axis=0).astype(np.int64)   # (N^2,8)
C2=np.tile(C,(N,1)).astype(np.int64)
print('pairs',C1.shape,flush=True)
D=4
target=(4.0/q)**4
print('target (4/7)^4 = %.6f'%target,flush=True)
C1t=torch.from_numpy(C1); C2t=torch.from_numpy(C2)
def proj_mats(U):
    # U: (8,7,4) complex -> M (8,7,7) = U U^dag
    return torch.matmul(U, U.conj().transpose(1,2))
def probability(U):
    M=proj_mats(U)
    prod=torch.ones(C1t.shape[0],dtype=torch.complex128)
    for i in range(8):
        idx=C1t[:,i]*q+C2t[:,i]
        vals=torch.gather(M[i].reshape(-1),0,idx)
        prod=prod*vals
    return prod.mean().real
best=(0.0,None)
for restart in range(3):
    # unconstrained complex parameters; orthonormalize by QR in the forward
    A=torch.randn(8,q,D,dtype=torch.float64)+1j*torch.randn(8,q,D,dtype=torch.float64)
    A.requires_grad_(True)
    opt=torch.optim.Adam([A],lr=0.05)
    for step in range(400):
        opt.zero_grad()
        Qm,_=torch.linalg.qr(A)    # (8,7,4) orthonormal columns
        p=probability(Qm)
        loss=-p
        loss.backward()
        opt.step()
        if step%50==0:
            print('restart %d step %d p=%.6f t=%.0f'%(restart,step,p.item(),time.time()-t0),flush=True)
        if p.item()>best[0]:
            best=(p.item(),Qm.detach().clone())
print('BEST p = %.6f  (target %.6f, ratio %.3e)'%(best[0],target,best[0]/target),flush=True)
np.save('parent_projection_best.npy',best[1].numpy())
