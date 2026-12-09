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
c0=s[:r].copy(); c0=c0/np.linalg.norm(c0)
c1=np.ones(r)/np.sqrt(r)
Acur=torch.tensor(U[:,:r],dtype=torch.complex128)
Bcur=torch.tensor(Vh[:r,:].T,dtype=torch.complex128)
def polar(X):
    G=X.conj().transpose(0,1)@X
    ev,V=torch.linalg.eigh(G)
    inv=V@torch.diag(ev.clamp(min=1e-12).rsqrt().to(torch.complex128))@V.conj().transpose(0,1)
    return X@inv
def build(A_,B_,c):
    M=(A_@torch.diag(torch.tensor(c,dtype=torch.complex128))@B_.transpose(0,1))
    return M.reshape((4,)*8).permute(*invperm)
def loss34(T):
    L=0.0
    for S in subs:
        if tuple(sorted(S))==failT: continue
        c2=[k for k in range(8) if k not in S]
        M=T.permute(*S,*c2).reshape(256,256); rho=M@M.conj().T
        L=L+((rho-I).abs()**2).sum()
    return L
def tangent(A_,G):
    S=A_.conj().transpose(0,1)@G; H=(S+S.conj().transpose(0,1))/2
    return G-A_@H
def correct(c,steps,lr,label):
    global Acur,Bcur
    best=1e9
    for it in range(steps):
        Acur.requires_grad_(True); Bcur.requires_grad_(True)
        T=build(Acur,Bcur,c); L=loss34(T); L.backward()
        with torch.no_grad():
            ZA=tangent(Acur,Acur.grad); ZB=tangent(Bcur,Bcur.grad)
            Acur=polar(Acur-lr*ZA); Bcur=polar(Bcur-lr*ZB)
        v=float(L.detach()); best=min(best,v)
        Acur.detach_(); Bcur.detach_()
    with torch.no_grad():
        T=build(Acur,Bcur,c); L=float(loss34(T))
        c2=[k for k in range(8) if k not in FAIL]
        M=T.permute(*FAIL,*c2).reshape(256,256); rho=M@M.conj().T
        dev=float(((rho-I).abs()**2).sum())
    print(f'{label} L34 {L:.6f} ({L*256:.3f}/256) faildev {dev:.6f} TOT {(L+dev)*256:.3f}/256',flush=True)
    return L,dev
if __name__=='__main__':
    nsteps=int(sys.argv[1]) if len(sys.argv)>1 else 21
    steps=int(sys.argv[2]) if len(sys.argv)>2 else 50
    lr=float(sys.argv[3]) if len(sys.argv)>3 else 0.01
    t0=time.time()
    for i,t in enumerate(np.linspace(0,1,nsteps)):
        c=(1-t)*c0+t*c1; c=c/np.linalg.norm(c)
        correct(c,steps,lr,f't={t:.2f}')
    print('DONE t',time.time()-t0,flush=True)
