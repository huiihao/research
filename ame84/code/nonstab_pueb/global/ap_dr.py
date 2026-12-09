"""AP / difference-map sampling of the 4-uniform rank-64 manifold.

usage: python ap_dr.py mode iters nstarts [beta]
  mode = ap | dr
Records constraint loss of the rank-64 shadow each iteration; success = loss<1e-6.
"""
import numpy as np, time, sys, json
import proj
rng=np.random.default_rng(0)
mode=sys.argv[1] if len(sys.argv)>1 else 'ap'
iters=int(sys.argv[2]) if len(sys.argv)>2 else 60
nstarts=int(sys.argv[3]) if len(sys.argv)>3 else 3
beta=float(sys.argv[4]) if len(sys.argv)>4 else 1.0

def rand_proj():
    V=np.linalg.qr(rng.standard_normal((1024,64))+1j*rng.standard_normal((1024,64)))[0]
    return V@V.conj().T

res=[]
for st in range(nstarts):
    P=rand_proj()
    z=P.copy()
    t0=time.time(); hist=[]
    for it in range(iters):
        if mode=='ap':
            P=proj.proj_R(proj.proj_A(P))
        else:
            x=proj.proj_A(z); y=proj.proj_R(x); z=z+beta*(y-x)
            P=y
        L=proj.constraint_loss(P)
        hist.append(L)
        if it%10==0:
            print(f'[{mode} st{st}] it {it} L_A {L:.6e} t {time.time()-t0:.1f}s',flush=True)
        if L<1e-9: break
    L=proj.constraint_loss(P)
    res.append((st,float(L),len(hist),time.time()-t0))
    print(f'[{mode} st{st}] DONE L_A {L:.3e} iters {len(hist)} t {time.time()-t0:.1f}s',flush=True)
    np.save(rf'D:/lefttosolve/agents/nonstab_pueb/global/{mode}_P_st{st}.npy',P)
print('SUMMARY',res)
