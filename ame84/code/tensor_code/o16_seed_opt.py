import torch, numpy as np, time, sys
from itertools import combinations
torch.set_default_dtype(torch.float64); torch.set_num_threads(8)
sys.path.insert(0,'.')
import o16_twoblock as OB
subs=OB.subs; I=OB.I; pairs=OB.pairs
psiM=OB.psiM; psiO=OB.psiO
T1name=sys.argv[1] if len(sys.argv)>1 else 'O16/O16'
seed=int(sys.argv[2]) if len(sys.argv)>2 else 0
iters=int(sys.argv[3]) if len(sys.argv)>3 else 300
lr=float(sys.argv[4]) if len(sys.argv)>4 else 0.02
T1,T2={'MDS/MDS':(psiM,psiM),'O16/O16':(psiO,psiO),'O16/MDS':(psiO,psiM)}[T1name]
torch.manual_seed(seed)
As=[(torch.randn(16,16,dtype=torch.complex128)).requires_grad_(True) for _ in range(4)]
opt=torch.optim.Adam(As,lr=lr)
best=9e9; t0=time.time(); bestd=None
for it in range(iters):
    opt.zero_grad(); Gs=[]
    for A in As:
        Q,R=torch.linalg.qr(A); dg=torch.diagonal(R); ph=dg/(dg.abs()+1e-30); Gs.append(Q*ph.conj().unsqueeze(0))
    T=OB.state_from(None,T1,T2,Gs); L,d=OB.loss_devs(T); L.backward(); opt.step()
    v=float(L.detach())
    if v<best: best=v; bestd=d
    if it%50==0: print(f'[{T1name} s{seed}] it {it} L {v:.6f} ({v*256:.3f}/256) good {sum(1 for x in d if x<1e-9)} best {best:.6f} t {time.time()-t0:.1f}',flush=True)
print(f'[{T1name} s{seed}] DONE best {best:.8f} ({best*256:.4f}/256) good {sum(1 for x in bestd if x<1e-9)} worst {sorted(bestd,reverse=True)[:3]}',flush=True)
