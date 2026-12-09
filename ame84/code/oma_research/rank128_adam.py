# -*- coding: utf-8 -*-
"""Rank-128 constrained search with Adam warmup then L-BFGS.
Usage: python rank128_adam.py INIT SEED U ITERS_ADAM [LAM_PENALTY]
  INIT in {rand, near, cluster:<file>, pfile:<file>}
U is four comma-separated parties (default 0,2,3,5).
"""
import sys, time
import numpy as np, torch
from itertools import combinations
torch.set_default_dtype(torch.float64)
N=65536
subs=[]
for S in combinations(range(8),4):
    if tuple(sorted(set(range(8))-set(S))) not in subs: subs.append(S)
I256=torch.eye(256,dtype=torch.complex128)/256
def set_U(U0):
    global U,comp,order,perm,fi,other_idx
    U=tuple(U0); comp=[k for k in range(8) if k not in U]; order=list(U)+comp
    perm=[order.index(i) for i in range(8)]
    fi=None
    for i,S in enumerate(subs):
        if set(S)==set(U) or set(S)==set(range(8))-set(U): fi=i
    assert fi is not None
    other_idx=[i for i in range(len(subs)) if i!=fi]
def orthonorm(X):
    G=X.conj().T@X; lam,V=torch.linalg.eigh(G); lam=lam.clamp_min(1e-14)
    return X@(V@torch.diag(lam.pow(-0.5).to(V.dtype))@V.conj().T)
def state_from(params):
    Ar,Ai,Br,Bi=params
    A=orthonorm(Ar+1j*Ai); B=orthonorm(Br+1j*Bi)
    M=(A@B.conj().T)/np.sqrt(128.0)
    return M.reshape((4,)*8).permute(*perm)
def devs_of(T):
    out=[]
    for S in subs:
        c=[k for k in range(8) if k not in S]
        M=T.permute(*S,*c).reshape(256,256); rho=M@M.conj().T
        out.append(((rho-I256).conj()*(rho-I256)).sum().real)
    return torch.stack(out)
def init_params(kind,seed,rng):
    if kind=='rand':
        Ar=rng.standard_normal((256,128))/np.sqrt(256*128); Ai=rng.standard_normal((256,128))/np.sqrt(256*128)
        Br=rng.standard_normal((256,128))/np.sqrt(256*128); Bi=rng.standard_normal((256,128))/np.sqrt(256*128)
    elif kind=='near':
        import ame_fullopt as A0
        T=np.asarray(A0.build_near(),dtype=complex).reshape((4,)*8)
        psi=T.reshape(-1); psi=psi/np.linalg.norm(psi); T=psi.reshape((4,)*8)
        M=np.transpose(T,axes=list(U)+comp).reshape(256,256)
        u,s,vh=np.linalg.svd(M)
        Ar=np.zeros((256,128));Ai=np.zeros((256,128));Br=np.zeros((256,128));Bi=np.zeros((256,128))
        Ar[:,:64]=u[:,:64].real;Ai[:,:64]=u[:,:64].imag;Br[:,:64]=vh.conj().T[:,:64].real;Bi[:,:64]=vh.conj().T[:,:64].imag
        Ar[:,64:]=rng.standard_normal((256,64))/np.sqrt(256*64);Ai[:,64:]=rng.standard_normal((256,64))/np.sqrt(256*64)
        Br[:,64:]=rng.standard_normal((256,64))/np.sqrt(256*64);Bi[:,64:]=rng.standard_normal((256,64))/np.sqrt(256*64)
    elif kind.startswith('pfile:'):
        a=np.load(kind[6:]); Ar,Ai,Br,Bi=a
        # perturb
        s=1e-3
        Ar=Ar+s*rng.standard_normal(Ar.shape); Ai=Ai+s*rng.standard_normal(Ai.shape)
        Br=Br+s*rng.standard_normal(Br.shape); Bi=Bi+s*rng.standard_normal(Bi.shape)
    else: raise ValueError(kind)
    return [torch.tensor(x) for x in (Ar,Ai,Br,Bi)]
def main():
    kind=sys.argv[1]; seed=int(sys.argv[2]); U0=tuple(int(x) for x in sys.argv[3].split(','))
    iters=int(sys.argv[4]) if len(sys.argv)>4 else 300
    lam=float(sys.argv[5]) if len(sys.argv)>5 else 0.0
    torch.set_num_threads(2); set_U(U0)
    rng=np.random.default_rng(seed)
    params=init_params(kind,seed,rng)
    for p in params: p.requires_grad_(True)
    opt=torch.optim.Adam(params,lr=0.02)
    best=(1e9,None); t0=time.time()
    def loss_fn():
        T=state_from(params); d=devs_of(T)
        L=d[other_idx].sum()
        if lam>0: L=L+lam*(d[other_idx]**2).sum()
        return L,d
    for it in range(iters):
        if it in (150,250): 
            for g in opt.param_groups: g['lr']*=0.5
        opt.zero_grad(); L,d=loss_fn(); L.backward(); opt.step()
        v=float(d[other_idx].sum().detach())
        if v<best[0]: best=(v,[x.detach().clone() for x in params])
        if it%50==0: print('  adam %d others %.4f/256 total %.4f/256 t %.1f'%(it,v*256,(v+float(d[fi].detach()))*256,time.time()-t0),flush=True)
    # L-BFGS polish
    params2=[x.clone().requires_grad_(True) for x in best[1]]
    opt2=torch.optim.LBFGS(params2,lr=1.0,max_iter=25,history_size=50,tolerance_grad=1e-16,tolerance_change=1e-18,line_search_fn='strong_wolfe')
    st={'best':best[0],'p':[x.detach().numpy().copy() for x in best[1]]}
    def closure():
        opt2.zero_grad()
        T=state_from(params2); d=devs_of(T); L=d[other_idx].sum()
        if lam>0: L=L+lam*(d[other_idx]**2).sum()
        L.backward()
        with torch.no_grad():
            v=float(d[other_idx].sum())
            if v<st['best']: st['best']=v; st['p']=[x.detach().numpy().copy() for x in params2]
        return L
    for k in range(4):
        opt2.step(closure)
    utag=''.join(map(str,U))
    np.save('D:/lefttosolve/oma-research/r128adam_%s_s%d_u%s.npy'%(kind.replace(':','_').replace('/','_')[:20],seed,utag),np.array(st['p']))
    print('DONE %s s%d U%s best others %.6f/256 total %.6f/256'%(kind,seed,U,st['best']*256,(st['best']+1/256)*256),flush=True)
if __name__=='__main__': main()
