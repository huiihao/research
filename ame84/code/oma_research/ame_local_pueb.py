import torch, numpy as np, time, sys
from itertools import combinations
torch.set_default_dtype(torch.float64)
subs=[]
for S in combinations(range(8),4):
    if tuple(sorted(set(range(8))-set(S))) not in subs: subs.append(S)
FAIL=(0,2,3,5); failT=tuple(sorted(FAIL))
I=torch.eye(256,dtype=torch.complex128)/256
import ame_fullopt as A
Astate=torch.tensor(A.build_near(),dtype=torch.complex128)
Astate=Astate/Astate.norm()
def apply_local(Ps,T):
    for p in range(8):
        U=torch.linalg.matrix_exp(1j*(Ps[p]+Ps[p].conj().transpose(0,1)))
        perm=[p]+[k for k in range(8) if k!=p]; inv=np.argsort(perm)
        T=(U@T.permute(*perm).reshape(4,-1)).reshape((4,)*8).permute(*inv)
    return T
def loss_all(T):
    devs=[]
    for S in subs:
        cc=[k for k in range(8) if k not in S]
        M=T.permute(*S,*cc).reshape(256,256); rho=M@M.conj().T
        devs.append(((rho-I).abs()**2).sum())
    return torch.stack(devs)
def run(init,iters,lr,seed,tag):
    torch.manual_seed(seed)
    Ps=[]
    for p in range(8):
        if init=='zero': P=torch.zeros(4,4,dtype=torch.complex128)
        elif init=='small': P=0.1*(torch.randn(4,4,dtype=torch.complex128))
        else:
            U,_=torch.linalg.qr(torch.randn(4,4,dtype=torch.complex128)+1j*torch.randn(4,4,dtype=torch.complex128))
            H=-1j*torch.linalg.matrix_log(U) if False else torch.zeros(4,4,dtype=torch.complex128)
            # random Hermitian H via A+A^dag
            R=torch.randn(4,4,dtype=torch.complex128)+1j*torch.randn(4,4,dtype=torch.complex128)
            P=R
        Ps.append(P.clone().requires_grad_(True))
    z=torch.tensor([1.0,0.2],dtype=torch.float64,requires_grad=True)
    opt=torch.optim.Adam(Ps+[z],lr=lr)
    best=1e9; t0=time.time()
    for it in range(iters):
        opt.zero_grad()
        V=apply_local(Ps,Astate)
        zz=torch.complex(z[0],z[1])
        psi=Astate+zz*V; psi=psi/psi.norm()
        d=loss_all(psi); L=d.sum()
        L.backward(); opt.step()
        v=float(L.detach())
        if v<best: best=v
        if it%50==0:
            with torch.no_grad():
                V=apply_local(Ps,Astate); zz=torch.complex(z[0],z[1]); psi=Astate+zz*V; psi=psi/psi.norm()
                dd=loss_all(psi); faildev=float(dd[[tuple(sorted(S)) for S in subs].index(failT)])
                cc=[k for k in range(8) if k not in FAIL]; M=psi.permute(*FAIL,*cc).reshape(256,256); rank=int((torch.linalg.eigvalsh(M@M.conj().T)>1e-6).sum())
            print(f'[{tag}] it {it} L {v:.6f} ({v*256:.3f}/256) good {int((d.detach()<1e-9).sum())} fail {faildev:.6f} rank {rank} best {best:.6f} z {zz.detach().numpy()} t {time.time()-t0:.1f}s',flush=True)
    print(f'[{tag}] DONE best {best:.8f} ({best*256:.4f}/256)',flush=True)
if __name__=='__main__':
    inits=sys.argv[1].split(',') if len(sys.argv)>1 else ['zero','small','random']
    iters=int(sys.argv[2]) if len(sys.argv)>2 else 300
    for k,init in enumerate(inits):
        run(init,iters,0.01,k,f'{init}{k}')
