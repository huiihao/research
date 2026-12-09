"""Debug the component multiplication table for q16 (S2M3_2)."""
import numpy as np, itertools
from collections import defaultdict
import scipy.sparse as sp
Cst=np.load('gt_Cst.npy'); Ecoef=np.load('gt_center_idem.npy')
O=Cst.shape[0]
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
Bmat=np.array([e.toarray().ravel() for e in E])
q=16
eq=sum(Ecoef[q,i]*E[i] for i in range(O)).toarray()
coords=np.array([np.linalg.lstsq(Bmat.T,(eq@E[i].toarray()@eq).ravel(),rcond=None)[0] for i in range(O)])
U,S,Vh=np.linalg.svd(coords,full_matrices=False)
m2=int(np.sum(S>1e-6)); Bc=Vh[:m2]
print('m2',m2,'singular values tail',np.round(S[30:40],8))
p=np.einsum('ai,bj,ijk->abk',Bc,Bc,Cst)
mst=np.einsum('abk,ck->abc',p,Bc)
print('mst norm',np.linalg.norm(mst),'max',np.max(np.abs(mst)))
# check that the product lies in the component: residual of p projected onto Bc
resid=np.max(np.linalg.norm(p[a,b]-np.einsum('c,ck->k',mst[a,b],Bc)) for a in range(m2) for b in range(m2))
print('projection residual',resid)
# regular representation eigenvalues for a random element
rng=np.random.default_rng(0); r=rng.standard_normal(m2)
L=np.einsum('c,cba->ab',r,mst)
w=np.linalg.eigvals(L)
print('eig first 12',np.round(w[:12],6))
print('eig spread',np.max(w)-np.min(w),'unique count',len(np.unique(np.round(w,8))))
