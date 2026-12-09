"""n=2 ground-truth Wedderburn: minimal central idempotents and block matrices.

Loads gt_Cst.npy (136x136x136 structure constants) and gt_Zb.npy (136x17 center
basis) from stage9_n2_wedderburn_gt.py; rebuilds the orbital matrices E_i.
Outputs: 17 central idempotents (E-coefficients, traces, m,d), and for selected
orbitals the block matrices in a fixed left-ideal basis, per component.
"""
import numpy as np, itertools, time
from collections import defaultdict
import scipy.sparse as sp

t0=time.time()
Cst=np.load('gt_Cst.npy'); Zb=np.load('gt_Zb.npy')
O=Cst.shape[0]; mZ=Zb.shape[1]
print('O',O,'mZ',mZ)

# rebuild orbitals
def det(A): return (A[0][0]*A[1][1]-A[0][1]*A[1][0])%4
def mm(A,B): return tuple(tuple(sum(A[i][k]*B[k][j] for k in range(2))%4 for j in range(2)) for i in range(2))
J=((0,1),(3,0))
def is_sp(A):
    AT=tuple(zip(*A)); return mm(mm(AT,J),A)==tuple(tuple(x%4 for x in r) for r in J)
labels=[(a,b) for a in range(4) for b in range(4)]
Sp=[A for A in [((a,b),(c,d)) for a,b,c,d in itertools.product(range(4),repeat=4)]
    if det(A)%2==1 and is_sp(A)]
def act(A,v): return ((A[0][0]*v[0]+A[0][1]*v[1])%4,(A[1][0]*v[0]+A[1][1]*v[1])%4)
seen=set(); lorbits=[]
for a in labels:
    for b in labels:
        if (a,b) in seen: continue
        o=set((act(S,a),act(S,b)) for S in Sp); seen|=o; lorbits.append(sorted(o))
ltype={}
for t,o in enumerate(lorbits):
    for p in o: ltype[p]=t
X=[tuple(int(v) for v in A) for A in itertools.product(range(4),repeat=4)]
groups=defaultdict(list)
for ia,A in enumerate(X):
    for ib,B_ in enumerate(X):
        tt=[ltype[((A[2*s],A[2*s+1]),(B_[2*s],B_[2*s+1]))] for s in range(2)]
        groups[tuple(sorted(tt))].append((ia,ib))
keys=sorted(groups.keys())
E=[sp.lil_matrix((256,256)) for _ in range(O)]
for oi,k in enumerate(keys):
    for (ia,ib) in groups[k]: E[oi][ia,ib]=1.0
E=[e.tocsr() for e in E]
Bmat=np.array([e.toarray().ravel() for e in E])  # 136 x 65536

# identity coefficients in the E basis
cid,res,rank,sv=np.linalg.lstsq(Bmat.T, np.eye(256).ravel(), rcond=None)
print('identity reconstruction error:',np.linalg.norm(Bmat.T@cid-np.eye(256).ravel()))

# center coordinates of the identity
alpha,res2,rank2,sv2=np.linalg.lstsq(Zb,cid,rcond=None)
print('identity center coords residual:',np.linalg.norm(Zb@alpha-cid))

# center multiplication: z_a z_b = sum_k p[a,b,k] E_k, then express in the Zb basis
p=np.einsum('ia,jb,ijk->abk', Zb, Zb, Cst)   # (17,17,136)
Zp=np.linalg.pinv(Zb)                        # 17 x 136
Cz=np.einsum('abk,lk->abl', p, Zp)           # (17,17,17)
print('center multiplication computed, t',round(time.time()-t0,1))

# generic central element, left-multiplication matrix in the center basis
rng=np.random.default_rng(0)
r=rng.standard_normal(mZ)
Lz=np.einsum('c,cba->ab', r, Cz)
w,V=np.linalg.eig(Lz)
print('center eigenvalues distinct?', np.min(np.abs(np.subtract.outer(w,w)+np.eye(mZ)))>1e-6)

# minimal central idempotent coordinates (center basis)
Eid=[]
for q in range(mZ):
    P=np.eye(mZ,dtype=complex)
    for rr in range(mZ):
        if rr==q: continue
        P=P@(Lz-w[rr]*np.eye(mZ))/(w[q]-w[rr])
    Eid.append(P@alpha)
Eid=np.array(Eid)  # mZ x mZ coordinates in center basis
# E-basis coefficients
Ecoef=Eid@Zb.T  # mZ x O
# matrices
Emat=[sum(Ecoef[q,i]*E[i] for i in range(O)).toarray() for q in range(mZ)]
print('idempotents: sum = I?',np.linalg.norm(sum(Emat)-np.eye(256)))
print('orthogonality:',max(np.linalg.norm(Emat[q]@Emat[p]-(Emat[q] if q==p else 0)) for q in range(mZ) for p in range(mZ)))
print('centrality:',max(np.linalg.norm(Emat[q]@E[i].toarray()-E[i].toarray()@Emat[q]) for q in range(mZ) for i in range(0,O,17)))

# component dimensions m^2 via rank of {vec(e_q E_i e_q)}
comps=[]
for q in range(mZ):
    eq=Emat[q]
    mats=[]
    for i in range(O):
        M=eq@E[i].toarray()@eq
        mats.append(M.ravel())
    M=np.array(mats).T
    r_=int(np.linalg.matrix_rank(M,tol=1e-6))
    tr=float(np.trace(eq).real)
    comps.append((q,r_,tr,eq))
    print('component',q,'algebra dim',r_,'-> m~',round(r_**0.5),' trace',round(tr,6),' t',round(time.time()-t0,1))
np.savez('gt_n2_idempotents.npz', Ecoef=Ecoef, traces=np.array([c[2] for c in comps]), dims=np.array([c[1] for c in comps]))
print('saved gt_n2_idempotents.npz')
