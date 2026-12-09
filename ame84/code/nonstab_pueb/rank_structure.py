"""Why the same-pair orbit ansatz cannot lift the rank.

At the failing cut S, branch k of sum_k c_k (U_s U_s')^k|A> has flattening
(U_s^k) M (U_s'^k)^T.  With spectral projectors E_j of U_s,
   M(p) = sum_{j,m} p(lam_j lam_m) E_j M E_m,   so range M(p) subset V = span_j E_j P,
where P = range M (rank 64).  If dim V = 64 the rank can never exceed 64.
"""
import numpy as np
from itertools import combinations

subs=[]
for S in combinations(range(8),4):
    if tuple(sorted(set(range(8))-set(S))) not in subs: subs.append(S)
I=np.eye(256)/256
def flat(T,S):
    comp=[k for k in range(8) if k not in S]
    return T.transpose(list(S)+comp).reshape(256,256)

A=np.load(r'D:/lefttosolve/oma-research/sparse1024.npy').reshape((4,)*8)
A=A/np.linalg.norm(A)
devs=[]
for S in subs:
    M=flat(A,S); rho=M@M.conj().T
    devs.append((float(np.linalg.norm(rho-I)**2),S))
devs.sort(reverse=True); S=devs[0][1]
M=flat(A,S)
U_,s_,Vh=np.linalg.svd(M)
P=U_[:,:64]@U_[:,:64].conj().T
print('failing cut',S,'rank64 support trace',np.trace(P).real)

def embed(op,pos,n=4):
    mats=[np.eye(4)]*n; mats[pos]=op
    out=np.array([[1.0]])
    for X in mats: out=np.kron(out,X)
    return out
sl=list(S)

def dimV(projs,party):
    pos=sl.index(party)
    blocks=[]
    for j in range(4):
        Ej=embed(projs[j],pos)
        blocks.append((Ej@P).reshape(-1))
    B=np.array(blocks)          # 4 x 65536
    sv=np.linalg.svd(B,compute_uv=False)
    return int((sv>1e-8*sv[0]).sum()), sv

# Z eigenbasis projectors
Zprojs=[np.diag((np.arange(4)==j).astype(float)) for j in range(4)]
# X eigenbasis projectors (Fourier)
F=np.array([[1j**(a*b) for b in range(4)] for a in range(4)],dtype=complex)/2
Xprojs=[np.outer(F[:,j],F[:,j].conj()) for j in range(4)]
for name,pr in [('Z',Zprojs),('X',Xprojs)]:
    for party in S:
        d,sv=dimV(pr,party)
        print(f'dim span_j E_j^{name} P for party {party}: {d} (sv {sv[:4]} ... {sv[-2:]})')

# achievable rank of M(p) at S for the Z-orbit, random unimodular p
def class_matrices(M,T,s,sp,projs):
    comp=[k for k in range(8) if k not in T]
    assert (s in T)!=(sp in T)
    rowp,colp=(s,sp) if s in T else (sp,s)
    rpos=list(T).index(rowp); cpos=comp.index(colp)
    Erow=[embed(projs[j],rpos) for j in range(4)]
    Ecol=[embed(projs[m],cpos) for m in range(4)]
    lam=[1,1j,-1,-1j]
    A=[np.zeros((256,256),dtype=complex) for _ in range(4)]
    for j in range(4):
        for m in range(4):
            r=[k for k in range(4) if abs(lam[j]*lam[m]-lam[k])<1e-9][0]
            A[r]+=Erow[j]@M@Ecol[m]
    return A
s=S[0]; sp=[p for p in range(8) if p not in S][0]
As=class_matrices(M,S,s,sp,Zprojs)
rng=np.random.default_rng(0)
ranks=[]
for _ in range(200):
    p=np.exp(1j*rng.uniform(0,2*np.pi,4))
    Mm=sum(p[r]*As[r] for r in range(4))
    sv=np.linalg.svd(Mm,compute_uv=False)
    ranks.append(int((sv>1e-9*sv[0]).sum()))
print('Z-orbit at failing cut: rank of M(p) over 200 random phases: min',min(ranks),'max',max(ranks))
# also at a good separating cut
T=[T for T in subs if (s in T)!=(sp in T) and T!=S][0]
Mg=flat(A,T); Asg=class_matrices(Mg,T,s,sp,Zprojs)
ranks=[]
for _ in range(200):
    p=np.exp(1j*rng.uniform(0,2*np.pi,4))
    Mm=sum(p[r]*Asg[r] for r in range(4))
    sv=np.linalg.svd(Mm,compute_uv=False)
    ranks.append(int((sv>1e-9*sv[0]).sum()))
print('Z-orbit at good separating cut',T,': rank over 200 phases min',min(ranks),'max',max(ranks))
