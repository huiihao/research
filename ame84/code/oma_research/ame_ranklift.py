import torch, numpy as np, time, sys, math
import ame_fullopt as A
subs=A.subs
fail=(0,3,5,6)  # jiyong failing cut; for near use (0,2,3,5)
failc=[k for k in range(8) if k not in fail]
good=[S for S in subs if tuple(sorted(S))!=tuple(sorted(fail)) and tuple(sorted(set(range(8))-set(S)))!=tuple(sorted(fail))]
def marginals(T):
    out={}
    for S in subs:
        comp=[k for k in range(8) if k not in S]
        M=T.permute(*S,*comp).reshape(256,256)
        out[S]=M@M.conj().T
    return out
def loss_good(rho_by):
    L=0.0
    for S in good:
        rho=rho_by[S]
        L=L+((rho-torch.eye(256,dtype=rho.dtype,device=rho.device)/256).abs()**2).sum()
    return L
def rank_penalty(rho,kind,delta):
    lam=torch.linalg.eigvalsh(rho)
    lam=torch.clamp(lam,min=1e-12)
    if kind=='logdet':
        return -(lam+delta).log().sum()
    else:
        return (lam-1/256).abs().sum()
def run(init,kind,iters,lr,beta,delta,seed,tag,every=10):
    torch.manual_seed(seed)
    p=torch.tensor(init,dtype=torch.complex128).reshape(-1).clone().requires_grad_(True)
    opt=torch.optim.Adam([p],lr=lr)
    t0=time.time()
    for it in range(iters):
        opt.zero_grad()
        psi=p/p.norm(); T=psi.reshape((4,)*8)
        rhos=marginals(T)
        L=loss_good(rhos)+beta*rank_penalty(rhos[fail],kind,delta)
        L.backward(); opt.step()
        if it%every==0:
            with torch.no_grad():
                psi=p/p.norm(); T=psi.reshape((4,)*8); rhos=marginals(T)
                gd=float(loss_good(rhos)); lam=torch.linalg.eigvalsh(rhos[fail])
                rank=int((lam>1e-6).sum()); mx=float(lam[-1]); mini=float(lam[0])
                lampos=lam[lam>1e-6]
                print(f'[{tag}] it {it} good {gd:.6f} ({gd*256:.2f}/256) pen {float(rank_penalty(rhos[fail],kind,delta)):.4f} rank {rank} lam_min {mini:.2e} lam_max {mx:.5f} t {time.time()-t0:.1f}s',flush=True)
    print(f'[{tag}] DONE',flush=True)
if __name__=='__main__':
    kind=sys.argv[1]; tag=sys.argv[2]; iters=int(sys.argv[3]); lr=float(sys.argv[4]); beta=float(sys.argv[5]); delta=float(sys.argv[6])
    init=A.build_jiyong() if tag.startswith('jiyong') else A.build_near()
    run(init,kind,iters,lr,beta,delta,1,tag)
