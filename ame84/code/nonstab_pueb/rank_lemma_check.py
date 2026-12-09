"""Numerical check of the rank lemma on the exact rank-64 sparse state.

At any cut, flattening of sum_i c_i |A_i> is M = sum_i c_i M_i, so
rank M <= sum_i rank M_i.  For AME at the cut one needs rank M = 256.
Branches W^k|A> (W = Z_s Z_s', s in failing cut, s' outside) each have
rank exactly 64 at the failing cut; 2 branches -> rank <= 128, 3 -> <= 192,
4 -> <= 256.  Check ranks for random coefficients.
"""
import numpy as np
A=np.load(r'D:/lefttosolve/oma-research/sparse1024.npy').reshape((4,)*8)
A=A/np.linalg.norm(A)
S=(0,5,6,7); s,sp=S[0],1
comp=[k for k in range(8) if k not in S]
def flat(T,cut=S):
    cc=[k for k in range(8) if k not in cut]
    return T.transpose(list(cut)+cc).reshape(256,256)
Z=np.diag([1,1j,-1,-1j]).astype(complex)
def apply_Z(T,p,k):
    shape=[1]*8; shape[p]=4
    return T*np.array([Z[j,j]**k for j in range(4)]).reshape(shape)
branches=[A.copy()]
cur=A.copy()
for k in range(1,4):
    cur=apply_Z(apply_Z(cur,s,1),sp,1)
    branches.append(cur.copy())
rng=np.random.default_rng(0)
for k in [1,2,3,4]:
    ranks=[]
    for _ in range(20):
        c=rng.standard_normal(k)+1j*rng.standard_normal(k)
        c/=np.linalg.norm(c)
        M=sum(c[i]*flat(branches[i]) for i in range(k))
        sv=np.linalg.svd(M,compute_uv=False)
        ranks.append(int((sv>1e-9*sv.max()).sum()))
    print(f'k={k} branches at failing cut: rank(M) max {max(ranks)}, counts {sorted(set(ranks))}')
    # deviation of the normalized state
    best=1e9
    for _ in range(50):
        c=rng.standard_normal(k)+1j*rng.standard_normal(k); c/=np.linalg.norm(c)
        Psi=sum(c[i]*branches[i] for i in range(k)); Psi/=np.linalg.norm(Psi)
        dev=[]
        for T in [tuple(sorted(set(range(8))-set(x))) if x not in [] else x for x in [S]]:
            M=flat(Psi,S); rho=M@M.conj().T
            best=min(best,float(np.linalg.norm(rho-np.eye(256)/256)**2))
    print(f'   best failing-cut deviation over 50 random coeffs: {best:.6f} ({best*256:.4f}/256)')
