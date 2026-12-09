import torch, numpy as np, time, sys
import ame_fullopt as A
subs=A.subs
fail=(0,3,5,6)
good=[S for S in subs if tuple(sorted(S))!=tuple(sorted(fail)) and tuple(sorted(set(range(8))-set(S)))!=tuple(sorted(fail))]
def marginals(T):
    out={}
    for S in subs:
        comp=[k for k in range(8) if k not in S]
        M=T.permute(*S,*comp).reshape(256,256)
        out[S]=M@M.conj().T
    return out
def wdev(rho,a,b):
    diag=torch.diagonal(rho)
    off2=(rho.abs()**2).sum()-((diag.abs()**2).sum())
    return a*off2+b*((diag-1/256).abs()**2).sum()
def run(init,a,b,iters,lr,mu,seed,tag,every=10):
    torch.manual_seed(seed)
    p=torch.tensor(init,dtype=torch.complex128).reshape(-1).clone().requires_grad_(True)
    opt=torch.optim.Adam([p],lr=lr)
    t0=time.time()
    for it in range(iters):
        opt.zero_grad()
        psi=p/p.norm(); T=psi.reshape((4,)*8); rhos=marginals(T)
        L=0.0
        for S in good:
            L=L+((rhos[S]-torch.eye(256,dtype=torch.complex128)/256).abs()**2).sum()
        L=L+mu*wdev(rhos[fail],a,b)
        L.backward(); opt.step()
        if it%every==0:
            with torch.no_grad():
                psi=p/p.norm(); T=psi.reshape((4,)*8); rhos=marginals(T)
                gd=sum(float(((rhos[S]-torch.eye(256,dtype=torch.complex128)/256).abs()**2).sum()) for S in good)
                lam=torch.linalg.eigvalsh(rhos[fail]); rank=int((lam>1e-6).sum())
                print(f'[{tag}] it {it} good {gd:.6f} ({gd*256:.2f}/256) wdev {float(wdev(rhos[fail],a,b)):.6f} rank {rank} lam_max {float(lam[-1]):.5f} t {time.time()-t0:.1f}s',flush=True)
    print(f'[{tag}] DONE',flush=True)
if __name__=='__main__':
    tag=sys.argv[1]; a=float(sys.argv[2]); b=float(sys.argv[3]); iters=int(sys.argv[4]); lr=float(sys.argv[5]); mu=float(sys.argv[6])
    init=A.build_jiyong() if tag.startswith('jiyong') else A.build_near()
    run(init,a,b,iters,lr,mu,1,tag)
