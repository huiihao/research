"""Full-rank barrier search for AME(8,4).

Loss = L2 + lam * sum_A eps * Tr((rho_A + eps I)^{-1}),  L2 = sum_A ||rho_A - I/256||^2,
with the state always normalized (no N-scaling artifact).
Keeps all marginal spectra away from zero and searches for L2 < 3/256.

usage: python barrier_search.py INIT SEED EPS LAM STEPS LR
  INIT: near | sparse | gf4 | rand | rank128_five | rank128_seven | rank128_eight
Saves best state (as complex vector, normalized) and logs.
"""
import numpy as np, torch, sys, time
from itertools import combinations
torch.set_default_dtype(torch.float64)
N=65536
subs=[]
for S in combinations(range(8),4):
    if tuple(sorted(set(range(8))-set(S))) not in subs: subs.append(S)
I256=torch.eye(256,dtype=torch.complex128)/256
I256n=I256.numpy()
torch.set_num_threads(2)

def reconstruct_rank128(path):
    p=np.load(path).reshape(4,256,128)
    def orth(X):
        G=X.conj().T@X; lam,V=np.linalg.eigh(G); lam=np.clip(lam,1e-14,None)
        return X@(V@np.diag(lam**-0.5)@V.conj().T)
    U=(0,2,3,5); comp=[k for k in range(8) if k not in U]; order=list(U)+comp
    perm=[order.index(i) for i in range(8)]
    Ar,Ai,Br,Bi=p
    A=orth(Ar+1j*Ai); B=orth(Br+1j*Bi)
    M=(A@B.conj().T)/np.sqrt(128.0)
    return M.reshape((4,)*8).transpose(perm)

def load_init(kind,seed):
    if kind=='near':
        sys.path.insert(0,'D:/lefttosolve/oma-research')
        import ame_fullopt as A; T=A.build_near()
    elif kind=='sparse':
        T=np.load('D:/lefttosolve/oma-research/sparse1024.npy').reshape((4,)*8)
    elif kind=='gf4':
        T=np.load('D:/lefttosolve/oma-research/site_gf4_graph34.npy').reshape((4,)*8)
    elif kind=='rand':
        rng=np.random.default_rng(seed); T=rng.standard_normal((4,)*8)+1j*rng.standard_normal((4,)*8)
    elif kind.startswith('rank128_'):
        nm=kind.split('_',1)[1]
        T=reconstruct_rank128(f'D:/lefttosolve/oma-research/rank128_{nm}_state.npy')
    else: raise ValueError(kind)
    psi=np.asarray(T,dtype=complex).reshape(-1); psi/=np.linalg.norm(psi)
    return torch.tensor(np.concatenate([psi.real,psi.imag]))

def state_of(p):
    psi=p[:N]+1j*p[N:]; return psi/psi.norm()

def cut_rhos(psi):
    T=psi.reshape((4,)*8); out=[]
    for S in subs:
        comp=[k for k in range(8) if k not in S]
        M=T.permute(*S,*comp).reshape(256,256)
        out.append(M@M.conj().T)
    return out

def metrics(psi):
    rhos=cut_rhos(psi)
    ds=[]; minev=[]; ranks=[]
    for rho in rhos:
        r=rho.detach().numpy()
        d=float(np.linalg.norm(r-I256n)**2); ds.append(d)
        ev=np.linalg.eigvalsh((r+r.conj().T)/2)
        minev.append(float(ev.min()))
        ranks.append(int((ev>1e-12).sum()))
    return np.array(ds),np.array(minev),ranks

def main():
    kind=sys.argv[1]; seed=int(sys.argv[2]); eps=float(sys.argv[3]); lam=float(sys.argv[4])
    steps=int(sys.argv[5]); lr=float(sys.argv[6])
    p=load_init(kind,seed); p.requires_grad_(True)
    opt=torch.optim.Adam([p],lr=lr)
    best={'L2':1e9,'p':p.detach().numpy().copy(),'ds':None,'ranks':None,'minev':None}
    t0=time.time()
    for it in range(steps):
        opt.zero_grad()
        psi=state_of(p); rhos=cut_rhos(psi)
        L2=torch.tensor(0.0,dtype=torch.float64); B=torch.tensor(0.0,dtype=torch.float64)
        for rho in rhos:
            L2=L2+((rho-I256).abs()**2).sum()
            A=rho+eps*torch.eye(256,dtype=torch.complex128)
            B=B+eps*torch.linalg.inv(A).diagonal().real.sum()
        lam_it=lam*(1e-3)**(it/max(1,steps-1))
        (L2+lam_it*B).backward(); opt.step()
        if it%10==0 or it==steps-1:
            with torch.no_grad():
                psi=state_of(p); ds,minev,ranks=metrics(psi)
                L2v=float(ds.sum())
                if L2v<best['L2']:
                    best={'L2':L2v,'p':p.detach().numpy().copy(),'ds':ds,'ranks':ranks,'minev':minev}
                print(f'[{kind} s{seed} e{eps:g} l{lam:g}] it {it} L2 {L2v:.9f} ({L2v*256:.4f}/256) '
                      f'maxd {ds.max()*256:.4f}/256 minEv {minev.min():.2e} ranks {sorted(set(ranks))} lam {lam*(1e-3)**(it/max(1,steps-1)):.2e} '
                      f'[{time.time()-t0:.0f}s]',flush=True)
    ds,minev,ranks=metrics(state_of(torch.tensor(best['p'])))
    L2v=float(ds.sum())
    out=f'D:/lefttosolve/agents/nonstab_pueb/rank_region/barrier_{kind}_s{seed}_e{eps:g}_l{lam:g}.npy'
    np.save(out,best['p'])
    print(f'[{kind} s{seed}] DONE best L2 {L2v:.9f} ({L2v*256:.6f}/256) maxd {ds.max():.6e} '
          f'minEv {minev.min():.3e} ranks {sorted(set(ranks))} saved {out}',flush=True)
    np.save(out.replace('.npy','_ds.npy'),ds)

if __name__=='__main__':
    main()
