# -*- coding: utf-8 -*-
"""Deflation: force one extra defect cut flat under the rank-128 constraint.
Usage: python rank128_deflate.py CLUSTER U V W ITERS
"""
import sys, time, numpy as np, torch
from itertools import combinations
torch.set_default_dtype(torch.float64)
subs=[]
for S in combinations(range(8),4):
    if tuple(sorted(set(range(8))-set(S))) not in subs: subs.append(S)
I256=torch.eye(256,dtype=torch.complex128)/256
def set_U(U0):
    global U,comp,order,perm,fi
    U=tuple(U0); comp=[k for k in range(8) if k not in U]; order=list(U)+comp
    perm=[order.index(i) for i in range(8)]
    fi=None
    for i,S in enumerate(subs):
        if set(S)==set(U) or set(S)==set(range(8))-set(U): fi=i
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
def main():
    cluster=sys.argv[1]; U0=tuple(int(x) for x in sys.argv[2].split(',')); V=tuple(int(x) for x in sys.argv[3].split(','))
    W=float(sys.argv[4]); iters=int(sys.argv[5])
    torch.set_num_threads(2); set_U(U0)
    vi=None
    for i,S in enumerate(subs):
        if set(S)==set(V) or set(S)==set(range(8))-set(V): vi=i
    assert vi is not None
    weights=torch.ones(len(subs)); weights[fi]=0.0; weights[vi]=W
    a=np.load(cluster); params=[torch.tensor(x).requires_grad_(True) for x in a]
    opt=torch.optim.Adam(params,lr=0.005)
    t0=time.time(); best=(1e9,None)
    for it in range(iters):
        opt.zero_grad()
        T=state_from(params); d=devs_of(T); L=(weights*d).sum(); L.backward(); opt.step()
        with torch.no_grad():
            truesum=float(d.sum()*256)
            if truesum<best[0]: best=(truesum,[x.detach().clone() for x in params])
        if it%50==0:
            with torch.no_grad():
                dd=d.detach().numpy()*256
                print('  it %d wloss %.4f true %.4f defects %d best %.4f t %.1f'%(it,float(L.detach())*256,truesum,(dd>0.5).sum(),best[0],time.time()-t0),flush=True)
    # L-BFGS polish on the weighted loss
    p2=[x.clone().requires_grad_(True) for x in best[1]]
    opt2=torch.optim.LBFGS(p2,lr=1.0,max_iter=25,history_size=50,tolerance_grad=1e-16,tolerance_change=1e-18,line_search_fn='strong_wolfe')
    st={'best':best[0],'p':[x.detach().numpy().copy() for x in best[1]]}
    def closure():
        opt2.zero_grad(); T=state_from(p2); d=devs_of(T); L=(weights*d).sum(); L.backward()
        with torch.no_grad():
            ts=float(d.sum()*256)
            if ts<st['best']: st['best']=ts; st['p']=[x.detach().numpy().copy() for x in p2]
        return L
    for k in range(3): opt2.step(closure)
    utag=''.join(map(str,U)); vtag=''.join(map(str,V))
    np.save('D:/lefttosolve/oma-research/deflate_%s_%s_W%d.npy'%(utag,vtag,int(W)),np.array(st['p']))
    print('DONE U%s V%s W%d best true %.6f/256'%(U, V, W, st['best']),flush=True)
if __name__=='__main__': main()
