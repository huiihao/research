import torch, numpy as np, time, sys
from itertools import combinations
torch.set_default_dtype(torch.float64); torch.set_num_threads(8)
P=np.load('stab_V_projector.npy')
ev,V=np.linalg.eigh(P)
idx=np.where(ev>0.5)[0]
print('eigenvalues near 1:',len(idx),'others max',ev[np.where(ev<=0.5)[0]].max() if (ev<=0.5).any() else None)
W=V[:,idx]  # 1024 x 64 isometry, range V_S
Wt=torch.tensor(W,dtype=torch.complex128)
subs=[]
for S in combinations(range(8),4):
    if tuple(sorted(set(range(8))-set(S))) not in subs: subs.append(S)
I=torch.eye(256,dtype=torch.complex128)/256
def devs(M):
    psi=M.reshape((4,)*8)/8.0; out=[]
    for S in subs:
        cc=[k for k in range(8) if k not in S]
        A=psi.permute(*S,*cc).reshape(256,256); rho=A@A.conj().T
        out.append(((rho-I).abs()**2).sum())
    return out
def loss_of(M):
    d=devs(M); return sum(d),d
def run(seed,iters,lr=0.03):
    torch.manual_seed(seed)
    A=torch.randn(64,64,dtype=torch.complex128).requires_grad_(True)
    opt=torch.optim.Adam([A],lr=lr)
    best=9e9; bd=None; t0=time.time()
    for it in range(iters):
        opt.zero_grad()
        Q,R=torch.linalg.qr(A)
        dg=torch.diagonal(R); ph=dg/(dg.abs()+1e-30); U=Q*ph.conj().unsqueeze(0)
        M=Wt@U
        d=devs(M); L=sum(d)
        L.backward(); opt.step()
        v=float(L.detach()); dd=[float(x.detach()) for x in d]
        if v<best: best=v; bd=dd
        if it%50==0: print(f'[seed {seed}] it {it} L {v:.6f} ({v*256:.3f}/256) good {sum(1 for x in dd if x<1e-9)} best {best:.6f} t {time.time()-t0:.1f}',flush=True)
    print(f'[seed {seed}] DONE best {best:.8f} ({best*256:.4f}/256) good {sum(1 for x in bd if x<1e-9)} worst {sorted(bd,reverse=True)[:3]}',flush=True)
    return best
if __name__=='__main__':
    seed=int(sys.argv[1]) if len(sys.argv)>1 else 0
    iters=int(sys.argv[2]) if len(sys.argv)>2 else 200
    run(seed,iters)
