import torch, numpy as np, time, sys
from itertools import combinations
torch.set_default_dtype(torch.float64)
subs=[]
for W in combinations(range(8),4):
    if tuple(sorted(set(range(8))-set(W))) not in subs: subs.append(W)
T3=(5,6,7)
mixed=[W for W in subs if len(set(W)&set(T3)) in (1,2)]
I=torch.eye(256,dtype=torch.complex128)/256
import ame_fullopt as A
M_NS=np.array(A.build_near(),dtype=np.complex128).reshape(-1)
# flatten across S=(0..4)|T=(5..7)
perm=list(range(5))+[5,6,7]; inv=np.argsort(perm)
Mflat=M_NS.reshape((4,)*8).transpose(perm).reshape(1024,64)
W0=8.0*Mflat  # isometry
print('W0†W0 err',np.abs(W0.conj().T@W0-np.eye(64)).max(),flush=True)
def retract(Y):
    Q,R=torch.linalg.qr(Y)
    return Q
def tr_party(T,q):
    a=2*q; b=2*q+1
    U=torch.diagonal(T,dim1=b,dim2=10+b).sum(-1)
    newpos={k:i for i,k in enumerate([k for k in range(10) if k!=b])}
    aa=newpos[a]; bb=9+newpos[a]
    V=torch.diagonal(U,dim1=aa,dim2=bb).sum(-1)
    return V.reshape(256,256)
def constr_loss(W):
    P=W@W.conj().transpose(0,1)  # 1024x1024
    T=P.reshape((2,)*20)
    targets=torch.eye(256,dtype=torch.complex128)/4
    L=0.0
    for i in range(5):
        Tr=tr_party(T,i)
        L=L+((Tr-targets).abs()**2).sum()
    return L
def polar(X):
    G=X.conj().transpose(0,1)@X
    ev,V=torch.linalg.eigh(G)
    inv=V@torch.diag(ev.clamp(min=1e-12).rsqrt().to(torch.complex128))@V.conj().transpose(0,1)
    return X@inv
def tangent(W,G):
    Sg=W.conj().transpose(0,1)@G
    H=(Sg+Sg.conj().transpose(0,1))/2
    return G-W@H
def project(W_init,iters=200,lr=0.05):
    W=polar(torch.tensor(W_init,dtype=torch.complex128))
    best=1e9
    for it in range(iters):
        W=W.clone().requires_grad_(True)
        L=constr_loss(W); L.backward()
        with torch.no_grad():
            Z=tangent(W,W.grad); W=polar(W-lr*Z)
        best=min(best,float(L.detach()))
    with torch.no_grad(): L=float(constr_loss(W))
    return W.detach().numpy(),L
def loss_mixed_T(T):
    L=0.0; d=[]
    for Wc in mixed:
        cc=[k for k in range(8) if k not in Wc]
        M=T.permute(*Wc,*cc).reshape(256,256); rho=M@M.conj().T
        dev=((rho-I).abs()**2).sum(); L=L+dev; d.append(dev)
    return L,torch.stack(d)
def opt_U(W_np,iters=200,lr=0.02,seed=0,start='haar'):
    torch.manual_seed(seed)
    if start=='id':
        H0=torch.zeros(64,64,dtype=torch.complex128)
    else:
        H0=torch.randn(64,64,dtype=torch.complex128); H0=H0+H0.conj().transpose(0,1)
    P=H0.clone().requires_grad_(True)
    opt=torch.optim.Adam([P],lr=lr)
    Mt=torch.tensor(W_np,dtype=torch.complex128)
    best=1e9; bestd=None
    for it in range(iters):
        opt.zero_grad()
        H=P+P.conj().transpose(0,1); U=torch.linalg.matrix_exp(1j*H)
        M=Mt@U.transpose(0,1)
        T=(M/8.0).reshape((4,)*8)
        L,d=loss_mixed_T(T)
        L.backward(); opt.step()
        v=float(L.detach())
        if v<best: best=v; bestd=d.detach().clone()
    return best,bestd
if __name__=='__main__':
    rng=np.random.default_rng(0)
    for eps in [0.02,0.05,0.1]:
        for s in range(2):
            D=rng.normal(size=(1024,64))+1j*rng.normal(size=(1024,64))
            D=D/np.linalg.norm(D)*np.linalg.norm(W0)
            Wp=W0+eps*D
            t0=time.time()
            W,Lc=project(Wp,iters=150,lr=0.02)
            b1,d1=opt_U(W,iters=200,lr=0.02,seed=100*int(eps*100)+s,start='id')
            b2,d2=opt_U(W,iters=200,lr=0.02,seed=100*int(eps*100)+s+1,start='haar')
            print(f'eps {eps} s {s} constr {Lc:.3e} U(id) {b1:.5f} ({b1*256:.2f}/256) U(haar) {b2:.5f} ({b2*256:.2f}/256) best {(min(b1,b2))*256:.2f}/256 t {time.time()-t0:.1f}s',flush=True)
