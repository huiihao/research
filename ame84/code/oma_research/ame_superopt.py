import torch, numpy as np, time, sys
from itertools import combinations
torch.set_default_dtype(torch.float64)
import ame_fullopt as A
subs=A.subs
I=torch.eye(256,dtype=torch.complex128)/256
def flat(psi,S):
    comp=[k for k in range(8) if k not in S]
    return torch.tensor(psi.reshape((4,)*8).transpose(list(S)+comp).reshape(256,256),dtype=torch.complex128)
def run_pair(psi1,psi2,name,starts=20,steps=400,lr=0.05):
    Xs=[]
    for S in subs:
        M1=flat(psi1,S); M2=flat(psi2,S)
        Xs.append((M1@M1.conj().T, M2@M2.conj().T, M1@M2.conj().T))
    X00=torch.stack([x[0] for x in Xs]); X11=torch.stack([x[1] for x in Xs]); X01=torch.stack([x[2] for x in Xs])
    best=1e9; bestz=None; t0=time.time()
    for st in range(starts):
        torch.manual_seed(st)
        z=torch.randn(2,dtype=torch.float64)*1.0
        z.requires_grad_(True); opt=torch.optim.Adam([z],lr=lr)
        for it in range(steps):
            opt.zero_grad()
            zz=torch.complex(z[0],z[1])
            den=1+zz.abs()**2
            rho=(X00+zz*X01+zz.conj()*X01.conj().transpose(1,2)+ (zz.abs()**2)*X11)/den
            L=((rho-I).abs()**2).sum()
            L.backward(); opt.step()
        with torch.no_grad():
            zz=torch.complex(z[0],z[1]); den=1+zz.abs()**2
            rho=(X00+zz*X01+zz.conj()*X01.conj().transpose(1,2)+(zz.abs()**2)*X11)/den
            devs=((rho-I).abs()**2).sum(dim=(1,2))
            L=float(devs.sum()); mx=float(devs.max()); good=int((devs<1e-9).sum())
        if L<best: best=L; bestz=complex(zz.detach().numpy()); bmx=mx; bgood=good
        if st%5==0: print(f'[{name}] start {st} L {L:.6f} ({L*256:.3f}/256) best {best:.6f} t {time.time()-t0:.1f}s',flush=True)
    print(f'[{name}] DONE best {best:.8f} ({best*256:.4f}/256) good {bgood} max {bmx:.8f} z {bestz}',flush=True)
    return best,bestz
if __name__=='__main__':
    Apsi=A.build_jiyong().reshape(-1).astype(np.complex128)
    Bpsi=A.build_near().reshape(-1).astype(np.complex128)
    Spsi=np.load('sparse1024.npy')
    Spsi=Spsi/np.linalg.norm(Spsi)
    which=sys.argv[1]
    if which=='BS': run_pair(Bpsi,Spsi,'B+S')
    elif which=='AB': run_pair(Apsi,Bpsi,'A+B')
    elif which=='AS': run_pair(Apsi,Spsi,'A+S')
