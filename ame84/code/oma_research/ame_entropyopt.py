import torch, numpy as np, time, sys, math
import ame_fullopt as A
subs=A.subs
N=65536
def cut_rhos(psi):
    T=psi.reshape((4,)*8)
    rhos=[]
    for S in subs:
        comp=[k for k in range(8) if k not in S]
        M=T.permute(*S,*comp).reshape(256,256)
        rhos.append(M@M.conj().T)
    return rhos
def entropy_loss(psi):
    L=0.0
    for rho in cut_rhos(psi):
        lam=torch.linalg.eigvalsh(rho)
        lam=torch.clamp(lam,min=1e-14)
        L=L+math.log(256.0)+(lam*lam.log()).sum()
    return L
def maxeig_loss(psi):
    L=0.0
    for rho in cut_rhos(psi):
        lam=torch.linalg.eigvalsh(rho)
        L=L+lam[-1]
    return L
def purity_dev(psi):
    tot=0.0; worst=0.0
    for rho in cut_rhos(psi):
        d=float((rho.conj()*rho).sum().real-1/256)
        tot+=d; worst=max(worst,d)
    return tot,worst
def run(init,iters,lr,seed,tag,which='entropy'):
    torch.manual_seed(seed)
    p=torch.tensor(init,dtype=torch.complex128).reshape(-1).clone().requires_grad_(True)
    opt=torch.optim.Adam([p],lr=lr)
    t0=time.time()
    for it in range(iters):
        opt.zero_grad()
        psi=p/p.norm()
        L=entropy_loss(psi) if which=='entropy' else maxeig_loss(psi)
        L.backward(); opt.step()
        if it%5==0:
            with torch.no_grad():
                psi=p/p.norm(); pur,worst=purity_dev(psi)
            print(f'[{tag}] it {it} obj {float(L):.6f} purityL {pur:.6f} ({pur*256:.2f}/256) worst {worst:.6f} t {time.time()-t0:.1f}s',flush=True)
    with torch.no_grad():
        pur,worst=purity_dev(p/p.norm())
    print(f'[{tag}] DONE purityL {pur:.8f} ({pur*256:.3f}/256) worst {worst:.8f}',flush=True)
if __name__=='__main__':
    which=sys.argv[1]; tag=sys.argv[2]; iters=int(sys.argv[3]); lr=float(sys.argv[4])
    init=A.build_jiyong() if tag.startswith('jiyong') else A.build_near()
    run(init,iters,lr,1,tag,which)
