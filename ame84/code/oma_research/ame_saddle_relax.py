import numpy as np, torch, time, sys
import ame_fullopt as A
N=65536; v=np.load('hess_jiyong_vec0.npy')
psi=A.build_jiyong().reshape(-1).astype(np.complex128)
I=torch.eye(256,dtype=torch.complex128)/256
def stats(p):
    with torch.no_grad():
        T=(p/p.norm()).reshape((4,)*8); L=0.0; worst=0.0; failrank=0; faildev=0.0
        for S in A.subs:
            comp=[k for k in range(8) if k not in S]
            M=T.permute(*S,*comp).reshape(256,256); rho=M@M.conj().T
            d=float(((rho-I).abs()**2).sum()); L+=d
            if d>worst: worst=d
            if tuple(sorted(S))==(0,3,5,6):
                lam=torch.linalg.eigvalsh(rho); failrank=int((lam>1e-6).sum()); faildev=d
    return L,worst,failrank,faildev
def run(t,iters,lr,seed=1):
    torch.manual_seed(seed)
    init=psi+t*(v[:N]+1j*v[N:]); init=init/np.linalg.norm(init)
    p=torch.tensor(init,dtype=torch.complex128).reshape(-1).clone().requires_grad_(True)
    opt=torch.optim.Adam([p],lr=lr)
    t0=time.time()
    print(f'[t={t}] start',stats(p),flush=True)
    for it in range(iters):
        opt.zero_grad(); psi_t=p/p.norm(); T=psi_t.reshape((4,)*8); L=0
        for S in A.subs:
            comp=[k for k in range(8) if k not in S]
            M=T.permute(*S,*comp).reshape(256,256); rho=M@M.conj().T
            L=L+((rho-I).abs()**2).sum()
        L.backward(); opt.step()
        if it%25==0:
            Ls,worst,fr,fd=stats(p)
            print(f'[t={t}] it {it} L {Ls:.6f} ({Ls*256:.2f}/256) worst {worst:.6f} failrank {fr} faildev {fd:.6f} t {time.time()-t0:.1f}s',flush=True)
    Ls,worst,fr,fd=stats(p)
    print(f'[t={t}] DONE L {Ls:.6f} ({Ls*256:.3f}/256) failrank {fr} faildev {fd:.6f}',flush=True)
    torch.save(p.detach(),f'D:/lefttosolve/oma-research/saddle_t{t}.pt')
if __name__=='__main__':
    t=float(sys.argv[1]); iters=int(sys.argv[2]); lr=float(sys.argv[3])
    run(t,iters,lr)
