"""Adam optimisation over U(64) of the 30 mixed-cut loss for a given 4-uniform P.

usage: python uopt_opt.py Pfile Mfile [steps] [nstarts]
Pfile: rank-64 projector; Mfile: transported flattening (1024x64) for the smart start.
"""
import numpy as np, torch, sys, time
from itertools import combinations
from scipy.linalg import logm
torch.set_default_dtype(torch.float64)

subs=[]
for S in combinations(range(8),4):
    if tuple(sorted(set(range(8))-set(S))) not in subs: subs.append(S)
S5=(0,1,2,3,5); comp=[k for k in range(8) if k not in S5]; pos={p:i for i,p in enumerate(list(S5)+comp)}
def classify(T):
    Tc=tuple(sorted(set(range(8))-set(T)))
    return 'inside' if (set(T)<=set(S5) or set(Tc)<=set(S5)) else 'mixed'
mixed=[T for T in subs if classify(T)=='mixed']
I256=torch.eye(256,dtype=torch.complex128)/256

Pfile=sys.argv[1]; Mfile=sys.argv[2] if len(sys.argv)>2 else None
steps=int(sys.argv[3]) if len(sys.argv)>3 else 150
nstarts=int(sys.argv[4]) if len(sys.argv)>4 else 2
P=np.load(Pfile)
w,V=np.linalg.eigh(P); W=V[:,np.argsort(w)[-64:]]
Wt=torch.tensor(W,dtype=torch.complex128)
print('P trace',np.trace(P).real,'projdev',np.linalg.norm(P@P-P),'isometry dev',np.linalg.norm(W.conj().T@W-np.eye(64)),flush=True)

def loss30(Ut):
    M=Wt@Ut.T/8.0
    T=M.reshape(4,4,4,4,4,4,4,4)
    L=torch.tensor(0.0,dtype=torch.float64)
    for cut in mixed:
        perm=[pos[p] for p in cut]+[pos[p] for p in range(8) if p not in cut]
        A=T.permute(perm).reshape(256,256)
        rho=A@A.conj().T
        L=L+((rho-I256).abs()**2).sum()
    return L

def param(A,B):
    H=(A+A.T)/2 + 1j*(B-B.T)/2
    return torch.linalg.matrix_exp(1j*H)

def U_from_np(U):
    H0=-1j*logm(U)
    return H0.real.copy(), H0.imag.copy()

starts=[]
if Mfile is not None:
    Mt=np.load(Mfile)
    Ustart=(8.0*(W.conj().T@Mt)).T   # 64x64, near-unitary
    # polar to nearest unitary
    Uu,sv,Vh=np.linalg.svd(Ustart); Ustart=Uu@Vh
    starts.append(('transported',Ustart))
starts.append(('Haar',np.linalg.qr(np.random.default_rng(0).standard_normal((64,64))+1j*np.random.default_rng(1).standard_normal((64,64)))[0]))
starts=starts[:nstarts]
best=(1e18,None,None)
for name,U0 in starts:
    A0,B0=U_from_np(U0)
    A=torch.tensor(A0,requires_grad=True); B=torch.tensor(B0,requires_grad=True)
    opt=torch.optim.Adam([A,B],lr=0.02)
    t0=time.time()
    for it in range(steps):
        opt.zero_grad()
        U=param(A,B); L=loss30(U); L.backward(); opt.step()
        if it%30==0:
            with torch.no_grad():
                print(f'  [{name}] it {it} loss {float(loss30(param(A,B)))*256:.6f}/256 t {time.time()-t0:.0f}s',flush=True)
    with torch.no_grad():
        L=float(loss30(param(A,B)))*256
    print(f'[{name}] DONE {L:.9f}/256',flush=True)
    if L<best[0]: best=(L,name,(A.detach().clone(),B.detach().clone()))
print('BEST',best[0],best[1])
np.save(Pfile.replace('.npy','_bestU.npy'), np.array(0))
