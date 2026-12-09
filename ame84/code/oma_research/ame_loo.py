import torch, numpy as np, time
from itertools import combinations
torch.set_default_dtype(torch.float64)
subs=[]
for W in combinations(range(8),4):
    if tuple(sorted(set(range(8))-set(W))) not in subs: subs.append(W)
T3=(5,6,7)
mixed=[W for W in subs if len(set(W)&set(T3)) in (1,2)]
I=torch.eye(256,dtype=torch.complex128)/256
vs=[(345,1021),(438,410),(603,416),(779,489)]
def pc(x): return bin(x).count('1')
def apply_pauli_np(v,x,z):
    idx=np.arange(1024); ph=(1j)**(pc(x&z))
    sign=np.array([(-1)**(pc(z & (b^x))) for b in range(1024)])
    return ph*sign*v[idx^x]
def projector(vs):
    P=np.zeros((1024,1024),dtype=complex)
    for a in range(1024):
        v=np.zeros(1024,dtype=complex); v[a]=1.0
        for (x,z) in vs: v=0.5*(v+apply_pauli_np(v,x,z))
        P[:,a]=v
    return P
def make_W(P,seed=0):
    rng=np.random.default_rng(seed)
    Om=rng.normal(size=(1024,64))+1j*rng.normal(size=(1024,64))
    Q,_=np.linalg.qr(P@Om); return Q[:,:64]
def loss_cuts(Mt,U,cuts):
    M=Mt@U.transpose(0,1); T=(M/8.0).reshape((4,)*8); L=0.0; d=[]
    for Wc in cuts:
        cc=[k for k in range(8) if k not in Wc]
        Mx=T.permute(*Wc,*cc).reshape(256,256); rho=Mx@Mx.conj().T
        dev=((rho-I).abs()**2).sum(); L=L+dev; d.append(dev)
    return L,torch.stack(d)
def opt(Mt,cuts,iters=80,lr=0.02,seed=0):
    torch.manual_seed(seed)
    H=torch.randn(64,64,dtype=torch.complex128); H=H+H.conj().transpose(0,1)
    P=H.clone().requires_grad_(True); optm=torch.optim.Adam([P],lr=lr)
    best=1e9
    for it in range(iters):
        optm.zero_grad()
        U=torch.linalg.matrix_exp(1j*(P+P.conj().transpose(0,1)))
        L,_=loss_cuts(Mt,U,cuts); L.backward(); optm.step(); best=min(best,float(L.detach()))
    return best
if __name__=='__main__':
    P=projector(vs); W=make_W(P,0); Mt=torch.tensor(W,dtype=torch.complex128)
    t0=time.time()
    for ci,c in enumerate(mixed):
        rest=[x for x in mixed if x!=c]
        b=opt(Mt,rest,iters=60,lr=0.02,seed=ci)
        with torch.no_grad():
            U=torch.eye(64,dtype=torch.complex128)
        print(f'cut {ci} {c} 29-loss {b:.5f} ({b*256:.3f}/256) t {time.time()-t0:.1f}s',flush=True)
