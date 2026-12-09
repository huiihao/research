import torch, numpy as np, time, sys
from itertools import combinations
torch.set_default_dtype(torch.float64)
torch.set_num_threads(4)
P=np.load('stab_V_projector.npy')
ev,V=np.linalg.eigh(P)
W=V[:,np.where(ev>0.5)[0]]  # 1024 x 64
Wt=torch.tensor(W,dtype=torch.complex128)
subs=[]
for S in combinations(range(8),4):
    if tuple(sorted(set(range(8))-set(S))) not in subs: subs.append(S)
I=torch.eye(256,dtype=torch.complex128)/256
def devs(M):
    psi=M.reshape((4,)*8)/8.0
    out=[]
    for S in subs:
        cc=[k for k in range(8) if k not in S]
        A=psi.permute(*S,*cc).reshape(256,256); rho=A@A.conj().T
        out.append(((rho-I).abs()**2).sum())
    return out
def run(seed,iters,lr0=0.03,tag=''):
    torch.manual_seed(seed)
    A=torch.randn(64,64,dtype=torch.complex128).requires_grad_(True)
    opt=torch.optim.Adam([A],lr=lr0)
    best=9e9; bestM=None; bestd=None; t0=time.time()
    for it in range(iters):
        if it in (300,600,800): 
            for g in opt.param_groups: g['lr']*=0.5
        opt.zero_grad()
        Q,R=torch.linalg.qr(A)
        dg=torch.diagonal(R); ph=dg/(dg.abs()+1e-30); U=Q*ph.conj().unsqueeze(0)
        M=Wt@U
        d=devs(M); L=sum(d)
        L.backward(); opt.step()
        v=float(L.detach())
        if v<best:
            best=v; bestM=M.detach().clone(); bestd=[float(x.detach()) for x in d]
        if it%100==0 or it==iters-1:
            dd=[float(x.detach()) for x in d]
            print(f'[{tag} s{seed}] it {it} L {v:.6f} ({v*256:.3f}/256) good {sum(1 for x in dd if x<1e-9)} best {best:.6f} ({best*256:.3f}/256) t {time.time()-t0:.1f}',flush=True)
    np.save(f'bestM_{tag}_{seed}.npy',bestM.numpy())
    print(f'[{tag} s{seed}] FINAL best {best:.9f} ({best*256:.4f}/256) good {sum(1 for x in bestd if x<1e-9)} worst {sorted(bestd,reverse=True)[:5]}',flush=True)
    return best
if __name__=='__main__':
    seed=int(sys.argv[1]); iters=int(sys.argv[2]); tag=sys.argv[3] if len(sys.argv)>3 else 'v1'
    run(seed,iters,tag=tag)
