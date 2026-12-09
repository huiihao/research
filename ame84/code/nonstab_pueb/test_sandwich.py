"""Exact test of a 4-branch Clifford-orbit superposition.

|Psi> = sum_{k=0}^{3} c_k (Z_s Z_s')^k |A>,  c = (1,1,1,-1)/2.

Z = diag(1,i,-1,-i).  p(x)=(1+x+x^2-x^3)/2 has p(1)=p(-1)=1, p(i)=i, p(-i)=-i,
so p(Z_s Z_s') is unitary.

At every cut T:
  both s,s' on the same side -> flattening = D M_A  or  M_A D^T, unitary if M_A is.
  s,s' separated             -> flattening = sum_k c_k Z_s^k M_A Z_s'^k  (sandwich).
The failing cut S of the 34/35 state is separated for s in S, s' outside.

Question: can the sandwich be unitary (1/16) at every separating cut?
"""
import numpy as np
from itertools import combinations

subs=[]
for S in combinations(range(8),4):
    if tuple(sorted(set(range(8))-set(S))) not in subs: subs.append(S)
I=np.eye(256)/256
Z=np.diag([1,1j,-1,-1j]).astype(complex)
C=np.array([1,1,1,-1],dtype=complex)/2.0
zpow=[[Z[j,j]**k for j in range(4)] for k in range(4)]

def flat(T,S):
    comp=[k for k in range(8) if k not in S]
    return T.transpose(list(S)+comp).reshape(256,256)

def apply_Z(T,p,k):
    shape=[1]*8; shape[p]=4
    return T*np.array(zpow[k%4]).reshape(shape)

def branch_sum(T,s,sp,c=C):
    out=np.zeros_like(T); cur=T.copy()
    for k in range(4):
        out+=c[k]*cur
        cur=apply_Z(apply_Z(cur,s,1),sp,1)
    return out

def devs(T):
    out=[]
    for S in subs:
        M=flat(T,S); rho=M@M.conj().T
        out.append((float(np.linalg.norm(rho-I)**2),S))
    out.sort(reverse=True); return out

def analyse(name,T,s,sp,c=C):
    Psi=branch_sum(T,s,sp,c); n=np.linalg.norm(Psi)
    print(f'-- {name}: Z on parties ({s},{sp}); ||sum||={n:.6f}')
    if n<1e-12: return None
    Psi=Psi/n
    d=devs(Psi)
    print('   worst cuts:',[(S,round(v,6),round(v*256,4)) for v,S in d[:3]])
    print('   cuts with dev<1e-18:',sum(1 for v,S in d if v<1e-18),'/35')
    return Psi,d

if __name__=='__main__':
    A=np.load(r'D:/lefttosolve/oma-research/sparse1024.npy').reshape((4,)*8)
    A=A/np.linalg.norm(A)
    d0=devs(A); fail=d0[0][1]
    print('sparse state worst',d0[:2],'failing',fail)
    best=1e9
    for s in fail:
        for sp in [p for p in range(8) if p not in fail]:
            r=analyse('sparse',A,s,sp)
            if r is not None:
                tot=sum(v for v,S in r[1]); best=min(best,tot)
                print('    total',tot,'(',tot*256,'/256 )')
    print('best total',best)
    # gate state
    import sys; sys.path.insert(0,r'D:/lefttosolve/oma-research')
    import ame_fullopt as AF
    B=AF.build_near(); B=B/np.linalg.norm(B)
    d0=devs(B); fail=d0[0][1]; print('gate state worst',d0[:2],'failing',fail)
    for s in fail:
        for sp in [p for p in range(8) if p not in fail]:
            r=analyse('gate',B,s,sp)
            if r is not None:
                tot=sum(v for v,S in r[1])
                print('    total',tot,'(',tot*256,'/256 )')
