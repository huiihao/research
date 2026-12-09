"""One-sided vs two-sided PUEB action in the 4-branch Z-orbit state.

s = 5 (inside the failing cut S=(0,5,6,7)), s' = 3 (outside).
For any unimodular p, the 15 cuts with s,s' on the SAME side of the cut
(one-sided action: flattening = p(W) M or M p(W)^T, p(W) unitary) stay exactly
max mixed.  The 10 cuts with s,s' SEPARATED (two-sided sandwich
sum_k c_k Z_s^k M Z_s'^k) are the ones the Hadamard identity cannot control.
"""
import numpy as np
from itertools import combinations
subs=[]
for S in combinations(range(8),4):
    if tuple(sorted(set(range(8))-set(S))) not in subs: subs.append(S)
I=np.eye(256)/256
A=np.load(r'D:/lefttosolve/oma-research/sparse1024.npy').reshape((4,)*8); A=A/np.linalg.norm(A)
Z=np.diag([1,1j,-1,-1j]).astype(complex); lam=np.array([1,1j,-1,-1j])
def apply_Z(T,p,k):
    shape=[1]*8; shape[p]=4
    return T*np.array([lam[j]**k for j in range(4)]).reshape(shape)
def make(pv,s,sp):
    out=np.zeros_like(A); Wk=A.copy()
    for k in range(4):
        coef=sum(pv[r]*(lam[r]**(-k)) for r in range(4))/4.0
        out+=coef*Wk
        Wk=apply_Z(apply_Z(Wk,s,1),sp,1)
    return out/np.linalg.norm(out)
def devs(T):
    out={}
    for S in subs:
        M=T.transpose(list(S)+[k for k in range(8) if k not in S]).reshape(256,256)
        rho=M@M.conj().T
        out[S]=float(np.linalg.norm(rho-I)**2)
    return out
s,sp=5,3
print('cut classes: separating =', sum(1 for S in subs if (s in S)!=(sp in S)), ' same-side =', sum(1 for S in subs if (s in S)==(sp in S)))
for label,pv in [('p=(i,1,i,1)',[1j,1,1j,1]),
                 ('p=(1,i,-1,-i)',[1,1j,-1,-1j]),
                 ('p=random1',list(np.exp(1j*np.array([0.7,2.1,4.0,5.5])))),
                 ('p=random2',list(np.exp(1j*np.array([1.1,0.3,2.9,4.4]))))]:
    Psi=make(np.array(pv),s,sp)
    d=devs(Psi)
    sep=[(S,d[S]) for S in subs if (s in S)!=(sp in S)]
    same=[(S,d[S]) for S in subs if (s in S)==(sp in S)]
    print(f'\n{label}: total {sum(d.values())*256:.4f}/256')
    print('  separating cuts (x256):', [(S,round(v*256,4)) for S,v in sep])
    print('  same-side max deviation (x256):', round(max(v for _,v in same)*256,12))
    print('  #separating cuts with dev<1e-18:', sum(1 for _,v in sep if v<1e-18), '/10')
