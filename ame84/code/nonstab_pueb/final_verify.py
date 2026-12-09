"""Final verification of all numbers for the k=4 report.

1. Seed reconstructed from scratch (note definition) vs sparse1024.npy.
2. Exact monomial branch c=e_3: 35 cuts, failing-cut sv[64].
3. Saved A (best total) and B (best failing cut) states: totals, good counts.
4. Support P: tr_rest P = 16 I_4, operator Schmidt rank 4.
"""
import numpy as np
from itertools import combinations

subs=[]
for S in combinations(range(8),4):
    if tuple(sorted(set(range(8))-set(S))) not in subs: subs.append(S)
I256=np.eye(256)/256
Z=np.diag([1,1j,-1,-1j]).astype(complex); lam=np.array([1,1j,-1,-1j])

def flat(T,S):
    comp=[k for k in range(8) if k not in S]
    return T.transpose(list(S)+comp).reshape(256,256)
def devs(T):
    return {S:float(np.linalg.norm(flat(T,S)@flat(T,S).conj().T-I256)**2) for S in subs}
def apply_Z(T,p,k):
    shape=[1]*8; shape[p]=4
    return T*np.array([lam[j]**k for j in range(4)]).reshape(shape)

# ---- 1. seed from scratch ----
b=[85,170,286,551,1051,2093,4136,8252,16439,32793]
pairs=[(0,2),(0,5),(0,6),(0,8),(0,9),(1,3),(1,5),(1,8),(2,5),(2,7),(3,5),(4,7),(5,6)]
psi=np.zeros(4**8,dtype=complex)
for m in range(1024):
    w=0
    for i in range(10):
        if (m>>i)&1: w^=b[i]
    q=0
    for i,j in pairs: q^=((m>>i)&1)&((m>>j)&1)
    psi[w]=(-1.0)**q/32.0
psi=psi.reshape((4,)*8)
ref=np.load(r'D:/lefttosolve/oma-research/sparse1024.npy').reshape((4,)*8)
print('seed reconstruction exact:',np.linalg.norm(psi-ref),' nonzeros',int((np.abs(psi)>1e-12).sum()))
A=ref/np.linalg.norm(ref)
d=devs(A); fail=max(d,key=d.get)
print('seed failing cut',fail,'(1-indexed parties',[8-i for i in fail],') loss',d[fail]*256,'/256, good',sum(1 for v in d.values() if v<1e-18),'/35')
M=flat(A,fail); sv=np.linalg.svd(M,compute_uv=False)
print('seed failing sv: sv[0]',sv[0],'sv[63]',sv[63],'sv[64]',sv[64])

# ---- 2. exact monomial branch W^3 A, W=Z_0 Z_1 (array axes) ----
s,sp=0,1
W3=A.copy()
for _ in range(3): W3=apply_Z(apply_Z(W3,s,1),sp,1)
d3=devs(W3)
print('\nmonomial W^3|A>: total',sum(d3.values())*256,'/256, good<1e-12',sum(1 for v in d3.values() if v<1e-12),'/35')
print('  failing cut dev',d3[fail]*256,'/256; max nonfailing',max(v for S,v in d3.items() if S!=fail))
M3=flat(W3,fail); sv3=np.linalg.svd(M3,compute_uv=False)
print('  sv[0]',sv3[0],'sv[63]',sv3[63],'sv[64]',sv3[64])

# ---- 3. saved A and B states ----
for tag in ['best4_total','best4_fail']:
    P=np.load(rf'D:/lefttosolve/agents/nonstab_pueb/{tag}_state.npy').reshape((4,)*8)
    c=np.load(rf'D:/lefttosolve/agents/nonstab_pueb/{tag}_coeffs.npy')
    dd=devs(P)
    print(f'\n{tag}: norm {np.linalg.norm(P):.12f}, coeffs {c}')
    print(f'  total {sum(dd.values())*256:.9f}/256, max {max(dd.values())*256:.6f}/256, good<1e-10 {sum(1 for v in dd.values() if v<1e-10)}/35')
    print(f'  failing cut {fail}: {dd[fail]*256:.6e}/256')
    MM=flat(P,fail); ss=np.linalg.svd(MM,compute_uv=False)
    print(f'  failing sv: min {ss.min():.6e}, max {ss.max():.6e}, sv[64] {ss[64]:.3e}, rank(1e-9) {int((ss>1e-9*ss.max()).sum())}')

# ---- 4. support P of the seed at the failing cut ----
U,s_,Vh=np.linalg.svd(flat(A,fail)); P=U[:,:64]@U[:,:64].conj().T
print('\nsupport P: trace',np.trace(P).real)
P8=P.reshape((4,)*8); Sl=list(fail)
def embed(op,pos,n=4):
    mats=[np.eye(4)]*n; mats[pos]=op; out=np.array([[1.0]])
    for X in mats: out=np.kron(out,X)
    return out
for k,p in enumerate(fail):
    rest=[i for i in range(4) if i!=k]
    T=P8.transpose(k,*rest,4+k,*[4+i for i in rest]).reshape(4,64,4,64)
    Q=np.einsum('arbr->ab',T)
    print(f'  tr_rest P on party {p}: eigenvalues {np.round(np.linalg.eigvalsh((Q+Q.conj().T)/2),9)}')
for A_,B_ in [((Sl[0],Sl[1]),(Sl[2],Sl[3])),((Sl[0],),(Sl[1],Sl[2],Sl[3]))]:
    rA=[Sl.index(p) for p in A_]; rB=[Sl.index(p) for p in B_]
    dA=4**len(A_); dB=4**len(B_)
    T=P.reshape(dA,dB,dA,dB).transpose(0,2,1,3).reshape(dA*dA,dB*dB)
    sch=np.linalg.svd(T,compute_uv=False); pr=np.round(sch**2,9); pr=pr[pr>1e-12]
    print(f'  operator Schmidt across {A_}|{B_}: rank {len(pr)}, weights {pr[:6]}')
