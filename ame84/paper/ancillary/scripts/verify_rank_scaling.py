"""Verify: (1) rank bound d_A >= 1/r - 1/256 and its saturation;
(2) the N-scaling artifact F(N) = sum ||N rho_A - I/256||^2 with min 35/38, 105/9728;
(3) evaluate the saved rank-128 state parameter files.
"""
import numpy as np, torch
from itertools import combinations
torch.set_default_dtype(torch.float64)
subs=[]
for S in combinations(range(8),4):
    if tuple(sorted(set(range(8))-set(S))) not in subs: subs.append(S)
I256=np.eye(256)/256

def flat(T,S):
    comp=[k for k in range(8) if k not in S]
    return T.transpose(list(S)+comp).reshape(256,256)

def cut_data(T,norm=True):
    out=[]
    for S in subs:
        M=flat(T,S)
        rho=M@M.conj().T
        if norm: rho=rho/np.trace(rho).real
        ev=np.linalg.eigvalsh((rho+rho.conj().T)/2)
        rank=int((ev>1e-12).sum())
        d=float(np.linalg.norm(rho-I256)**2)
        tr2=float(np.sum(ev**2))
        out.append(dict(S=S,rank=rank,d=d,tr2=tr2,ev=ev))
    return out

print('=== 1. rank bound ===')
for name,path in [('sparse1024(near, exact)','D:/lefttosolve/oma-research/sparse1024.npy'),
                  ('site_gf4_graph34','D:/lefttosolve/oma-research/site_gf4_graph34.npy')]:
    T=np.load(path).reshape((4,)*8).astype(complex); T=T/np.linalg.norm(T)
    cd=cut_data(T)
    bad=sorted([c for c in cd if c['d']>1e-12], key=lambda c:-c['d'])
    print(f'-- {name}: total L={sum(c["d"] for c in cd):.12f} ({sum(c["d"] for c in cd)*256:.6f}/256)')
    for c in bad[:4]:
        r=c['rank']; ev=c['ev']
        uniform=float(np.max(ev[ev>1e-12])-np.min(ev[ev>1e-12]))
        print(f'   cut {c["S"]}: rank {r}, d={c["d"]:.9f} ({c["d"]*256:.4f}/256), '
              f'1/r-1/256={(1/r-1/256) if r else float("nan"):.9f} ({(1/r-1/256)*256 if r else 0:.4f}/256), '
              f'tr2-1/256={c["tr2"]-1/256:.9f}, eigenvalue spread {uniform:.2e}')
    # inequality across all cuts
    worst=min(c['d']-(1/c['rank']-1/256) for c in cd if c['rank']>0)
    print(f'   min over cuts of (d - (1/r-1/256)) = {worst:.3e} (should be >=0)')
    # number of max-mixed cuts
    print(f'   cuts with d<1e-12: {sum(1 for c in cd if c["d"]<1e-12)}/35, ranks on those: {sorted(set(c["rank"] for c in cd if c["d"]<1e-12))}')

print()
print('=== 2. scaling artifact F(N) ===')
T=np.load('D:/lefttosolve/oma-research/sparse1024.npy').reshape((4,)*8).astype(complex); T=T/np.linalg.norm(T)
rhos=[flat(T,S)@flat(T,S).conj().T for S in subs]
def F(N): return float(sum(np.linalg.norm(N*r-I256)**2 for r in rhos))
Ns=np.linspace(0.85,1.0,301)
vals=np.array([F(N) for N in Ns]); i=int(np.argmin(vals))
print('grid min N %.10f F %.12f (%.9f/256)'%(Ns[i],vals[i],vals[i]*256))
print('F(35/38) =',F(35/38),' 105/9728 =',105/9728,' 3/256 =',3/256)
print('F(1) =',F(1),' (should be 3/256 =',3/256,')')
print('Sum Tr rho_A^2 =',sum(np.sum(r*r) for r in rhos),' (38/256 =',38/256,')')
# closed form
for N in [0.9,35/38,0.95,1.0]:
    print(f'  N={N:.8f}: F={F(N):.12f}  closed (38N^2-70N+35)/256={(38*N*N-70*N+35)/256:.12f}')

print()
print('=== 3. saved rank-128 states ===')
def orth(X):
    G=X.conj().T@X; lam,V=np.linalg.eigh(G); lam=np.clip(lam,1e-14,None)
    return X@(V@np.diag(lam**-0.5)@V.conj().T)
def state_from_params(params,U):
    comp=[k for k in range(8) if k not in U]; order=list(U)+comp
    perm=[order.index(i) for i in range(8)]
    Ar,Ai,Br,Bi=params
    A=orth(Ar+1j*Ai); B=orth(Br+1j*Bi)
    M=(A@B.conj().T)/np.sqrt(128.0)
    return M.reshape((4,)*8).transpose(perm)
for nm in ['five','seven','eight']:
    f=f'D:/lefttosolve/oma-research/rank128_{nm}_state.npy'
    p=np.load(f).reshape(4,256,128); print(f'-- {f}: params shape {p.shape}')
    for U in [(0,2,3,5)]:
        try:
            T=state_from_params(p,U); T=T/np.linalg.norm(T)
            cd=cut_data(T)
            tot=sum(c['d'] for c in cd)
            ds=sorted(cd,key=lambda c:-c['d'])
            print(f'   U={U}: total L={tot:.9f} ({tot*256:.6f}/256), worst cuts:')
            for c in ds[:4]:
                print(f'      {c["S"]}: d={c["d"]*256:.5f}/256 rank {c["rank"]}')
        except Exception as e:
            print('   error',e)
