import torch, numpy as np, time, sys
from itertools import combinations
torch.set_default_dtype(torch.float64)
subs=[]
for S in combinations(range(8),4):
    if tuple(sorted(set(range(8))-set(S))) not in subs: subs.append(S)
FAIL=(0,2,3,5); failT=tuple(sorted(FAIL))
perm=list(FAIL)+[k for k in range(8) if k not in FAIL]; invperm=np.argsort(perm)
I=torch.eye(256,dtype=torch.complex128)/256
r=128
import ame_fullopt as A
Astate=A.build_near().reshape((4,)*8).astype(np.complex128)
cc=[k for k in range(8) if k not in FAIL]
M0=Astate.transpose(list(FAIL)+cc).reshape(256,256)
U,s,Vh=np.linalg.svd(M0)
A0=torch.tensor(U[:,:r],dtype=torch.complex128); B0=torch.tensor(Vh[:r,:].T,dtype=torch.complex128)
def polar(X):
    Uu,ss,Vv=torch.linalg.svd(X,full_matrices=False)
    return Uu@Vv
def build(A,B):
    M=(A@B.transpose(0,1))/np.sqrt(r)
    return M.reshape((4,)*8).permute(*invperm)
def loss34(T):
    L=0.0
    for S in subs:
        if tuple(sorted(S))==failT: continue
        c2=[k for k in range(8) if k not in S]
        M=T.permute(*S,*c2).reshape(256,256); rho=M@M.conj().T
        L=L+((rho-I).abs()**2).sum()
    return L
def tangent(A,G):
    S=A.conj().transpose(0,1)@G
    H=(S+S.conj().transpose(0,1))/2
    return G-A@H
def run(lr=0.01,iters=400):
    Acur=A0.clone(); Bcur=B0.clone(); best=1e9; t0=time.time()
    for it in range(iters):
        Acur.requires_grad_(True); Bcur.requires_grad_(True)
        T=build(Acur,Bcur); L=loss34(T); L.backward()
        with torch.no_grad():
            ZA=tangent(Acur,Acur.grad); ZB=tangent(Bcur,Bcur.grad)
            Acur=(Acur-lr*ZA); Bcur=(Bcur-lr*ZB)
            Acur=polar(Acur); Bcur=polar(Bcur)
        v=float(L.detach())
        if v<best: best=v
        if it%50==0: print(f'it {it} L34 {v:.6f} ({v*256:.3f}/256) best {best:.6f} t {time.time()-t0:.1f}s',flush=True)
        Acur.detach_(); Bcur.detach_()
    with torch.no_grad():
        T=build(Acur,Bcur); L=loss34(T)
        c2=[k for k in range(8) if k not in FAIL]
        M=T.permute(*FAIL,*c2).reshape(256,256); rho=M@M.conj().T
        dev=float(((rho-I).abs()**2).sum()); rank=int((torch.linalg.eigvalsh(rho)>1e-6).sum())
    print(f'DONE L34 {float(L):.8f} ({float(L)*256:.4f}/256) faildev {dev:.8f} rank {rank} TOT {float(L)+dev:.8f}',flush=True)
if __name__=='__main__':
    run(lr=float(sys.argv[1]) if len(sys.argv)>1 else 0.01,iters=int(sys.argv[2]) if len(sys.argv)>2 else 400)
