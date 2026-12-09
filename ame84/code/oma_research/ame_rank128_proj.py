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
def proj(X):
    # X (256,r) -> closest isometry via polar
    G=X.conj().transpose(0,1)@X
    ev,V=torch.linalg.eigh(G)
    inv=V@torch.diag(ev.clamp(min=1e-12).rsqrt().to(torch.complex128))@V.conj().transpose(0,1)
    return X@inv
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
def run(seed=None,iters=400,lr=0.01):
    Apar=A0.clone().requires_grad_(True); Bpar=B0.clone().requires_grad_(True)
    opt=torch.optim.Adam([Apar,Bpar],lr=lr)
    best=1e9; t0=time.time()
    for it in range(iters):
        opt.zero_grad()
        with torch.no_grad():
            Ap=proj(Apar); Bp=proj(Bpar)
        A_=Apar+(Ap-Apar).detach(); B_=Bpar+(Bp-Bpar).detach()
        T=build(A_,B_); L=loss34(T)
        L.backward(); opt.step()
        with torch.no_grad():
            Apar.copy_(proj(Apar)); Bpar.copy_(proj(Bpar))
        v=float(L.detach())
        if v<best: best=v
        if it%50==0:
            print(f'it {it} L34 {v:.6f} ({v*256:.3f}/256) best {best:.6f} t {time.time()-t0:.1f}s',flush=True)
    with torch.no_grad():
        A_=proj(Apar); B_=proj(Bpar); T=build(A_,B_); L=loss34(T)
        c2=[k for k in range(8) if k not in FAIL]
        M=T.permute(*FAIL,*c2).reshape(256,256); rho=M@M.conj().T
        dev=float(((rho-I).abs()**2).sum()); rank=int((torch.linalg.eigvalsh(rho)>1e-6).sum())
    print(f'DONE L34 {float(L):.8f} ({float(L)*256:.4f}/256) faildev {dev:.8f} rank {rank} TOT {float(L)+dev:.8f}',flush=True)
    torch.save(T.detach(),'D:/lefttosolve/oma-research/rank128_proj.pt')
    return float(L)+dev
if __name__=='__main__':
    run(iters=int(sys.argv[1]) if len(sys.argv)>1 else 400, lr=float(sys.argv[2]) if len(sys.argv)>2 else 0.01)
