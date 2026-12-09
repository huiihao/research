"""Scan the minimal non-product 4-branch family on the exact rank-64 seed.

Branches: |A>, (P on s)|A>, (Q on s')|A>, (PQ)|A>   (s in failing cut, s' outside)
with P,Q single-ququart Paulis and a 4-vector of coefficients c.
At the failing cut each branch has rank 64; 4 branches can have rank 256.
At cuts with s,s' on the same side the flattening factor is
   sum_{ij} c_ij P^i Q^j  (16x16), which must be unitary;
at separating cuts it is a sandwich sum c_ij P^i M Q^j.
Scan P,Q in {X,Z,XZ}, 8 coefficient vectors, all 16 pairs; report 35-cut totals.
"""
import numpy as np
from itertools import combinations, product

subs=[]
for S in combinations(range(8),4):
    if tuple(sorted(set(range(8))-set(S))) not in subs: subs.append(S)
I256=np.eye(256)/256
A=np.load(r'D:/lefttosolve/oma-research/sparse1024.npy').reshape((4,)*8)
A=A/np.linalg.norm(A)

def devs(T):
    out=[]
    for S in subs:
        cc=[k for k in range(8) if k not in S]
        M=T.transpose(list(S)+cc).reshape(256,256); rho=M@M.conj().T
        out.append((float(np.linalg.norm(rho-I256)**2),S))
    out.sort(reverse=True); return out
d0=devs(A); S=d0[0][1]
print('seed worst',d0[0], 'failing',S)

X=np.array([[1 if (a+1)%4==b else 0 for b in range(4)] for a in range(4)],dtype=complex)
Z=np.diag([1,1j,-1,-1j]).astype(complex)
Paulis={'I':np.eye(4,dtype=complex),'X':X,'Z':Z,'XZ':X@Z}

def apply_local1(T,p,U):
    perm=[p]+[k for k in range(8) if k!=p]; inv=np.argsort(perm)
    return (U@T.transpose(perm).reshape(4,-1)).reshape((4,)*8).transpose(inv)

def devs_of(T):
    return devs(T)

coeffs=[]
for a in [1,-1,1j,-1j]:
    coeffs.append(np.array([1,1,1,a],dtype=complex)/2)
for a in [1,-1,1j,-1j]:
    coeffs.append(np.array([1,1,a,-a],dtype=complex)/2)
coeffs.append(np.array([1,1j,-1,-1j],dtype=complex)/2)
coeffs.append(np.array([1,1,-1,1],dtype=complex)/2)

best=(1e9,None)
for s in S:
    for sp in [p for p in range(8) if p not in S]:
        for Pname in ['X','Z','XZ']:
            for Qname in ['X','Z','XZ']:
                P=Paulis[Pname]; Q=Paulis[Qname]
                b0=A
                b1=apply_local1(A,s,P)
                b2=apply_local1(A,sp,Q)
                b3=apply_local1(apply_local1(A,s,P),sp,Q)
                for ci,c in enumerate(coeffs):
                    Psi=c[0]*b0+c[1]*b1+c[2]*b2+c[3]*b3
                    n=np.linalg.norm(Psi)
                    if n<1e-10: continue
                    Psi=Psi/n
                    d=devs(Psi); tot=sum(v for v,S2 in d)
                    if tot<best[0]:
                        best=(tot,(s,sp,Pname,Qname,ci,c.copy(),d))
                        print(f'NEW BEST total={tot*256:.5f}/256 good={sum(1 for v,_ in d if v<1e-18)} '
                              f's={s} sp={sp} P={Pname} Q={Qname} c={c} worst={d[0][1]}:{d[0][0]*256:.4f}/256',flush=True)
print('\nBEST',best[1][:5],'total',best[0]*256,'/256')
print('cuts',[(SS,round(v*256,4)) for v,SS in best[1][6][:6]])
