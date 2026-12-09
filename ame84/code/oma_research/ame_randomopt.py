import torch, numpy as np, time, sys
import ame_fullopt as A
subs=A.subs
def run(init,iters,lr,seed,tag,every=50):
    torch.manual_seed(seed)
    if init is None:
        p=(torch.randn(65536,dtype=torch.float64)+1j*torch.randn(65536,dtype=torch.float64)).requires_grad_(True)
    else:
        p=torch.tensor(init,dtype=torch.complex128).reshape(-1).clone().requires_grad_(True)
    opt=torch.optim.Adam([p],lr=lr)
    best=1e9; t0=time.time()
    for it in range(iters):
        opt.zero_grad()
        psi=p/p.norm(); T=psi.reshape((4,)*8); L=0
        for S in subs:
            comp=[k for k in range(8) if k not in S]
            M=T.permute(*S,*comp).reshape(256,256); rho=M@M.conj().T
            L=L+(rho.conj()*rho).sum().real
        L=L-35/256
        L.backward(); opt.step()
        v=float(L.detach().cpu())
        if v<best: best=v
        if it%every==0:
            print(f'[{tag}] it {it} L {v:.6f} ({v*256:.3f}/256) best {best:.6f} t {time.time()-t0:.1f}s',flush=True)
    print(f'[{tag}] DONE best {best:.8f} ({best*256:.4f}/256)',flush=True)
if __name__=='__main__':
    mode=sys.argv[1]; iters=int(sys.argv[2]); lr=float(sys.argv[3]); seed=int(sys.argv[4])
    init=None if mode=='random' else (A.build_jiyong() if mode=='jiyong' else A.build_near())
    run(init,iters,lr,seed,mode)
