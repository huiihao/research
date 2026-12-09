import numpy as np, itertools, time, sys
from itertools import combinations
import ame_fullopt as A
subs=A.subs; I=np.eye(256)/256
base=A.build_near().reshape((4,)*8).astype(np.complex128)
def flat(T,S):
    cc=[k for k in range(8) if k not in S]
    return T.transpose(list(S)+cc).reshape(256,256)
X0=[]; 
for S in subs: M=flat(base,S); X0.append(M@M.conj().T)
def loss_super(TB):
    zs=[0.5*np.exp(1j*np.pi*k/4) for k in range(8)]+[1.0*np.exp(1j*np.pi*k/4) for k in range(8)]+[2.0*np.exp(1j*np.pi*k/4) for k in range(8)]
    X1=[]; X01=[]
    for si,S in enumerate(subs):
        M1=flat(base,S); M2=flat(TB,S)
        X1.append(M2@M2.conj().T); X01.append(M1@M2.conj().T)
    best=1e9; bz=None; bd=None
    for z in zs:
        den=1+abs(z)**2; tot=0.0; mx=0.0; good=0
        for si,S in enumerate(subs):
            rho=(X0[si]+z*X01[si]+np.conj(z)*X01[si].conj().T+(abs(z)**2)*X1[si])/den
            d=float(np.linalg.norm(rho-I)**2); tot+=d; mx=max(mx,d)
            if d<1e-9: good+=1
        if tot<best: best=tot; bz=z; bd=(mx,good)
    return best,bz,bd
if __name__=='__main__':
    rng=np.random.default_rng(0); t0=time.time()
    perms=[tuple(range(8))]
    for _ in range(99): perms.append(tuple(rng.permutation(8)))
    bestall=1e9; bp=None
    for pi,P in enumerate(perms):
        TB=base.transpose(P)
        # failing cut of TB: find worst dev
        devs=[]
        for S in subs:
            M=flat(TB,S); rho=M@M.conj().T; devs.append((float(np.linalg.norm(rho-I)**2),S))
        devs.sort(reverse=True); fail=tuple(sorted(devs[0][1]))
        b,z,bd=loss_super(TB)
        if b<bestall: bestall=b; bp=(P,fail,z,bd)
        if pi%10==0: print(f'perm {pi} P {P} fail {fail} L {b:.6f} ({b*256:.3f}/256) best {bestall:.6f} t {time.time()-t0:.1f}s',flush=True)
    print('BEST',bestall,bestall*256,'perm',bp,flush=True)
