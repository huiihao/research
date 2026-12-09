"""Sanity checks on the extracted q16 block map: block(identity) and
block(e_q) should be I_6."""
import numpy as np, itertools
from collections import defaultdict
import scipy.sparse as sp
Cst=np.load('gt_Cst.npy'); Ecoef=np.load('gt_center_idem.npy')
d=np.load('gt_n2_block_q16.npz'); W=d['W']; B_all=d['B_all']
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
cid=np.linalg.lstsq(Bmat.T,np.eye(256).ravel(),rcond=None)[0]
Bc_id=np.einsum('j,jab->ab',cid,B_all)
Bq=np.einsum('j,jab->ab',Ecoef[16],B_all)
print('block(identity) - I6:',np.linalg.norm(Bc_id-np.eye(6)))
print('block(e16) - I6:',np.linalg.norm(Bq-np.eye(6)))
print('rank block(e16):',np.linalg.matrix_rank(Bq,tol=1e-6))
print('block(identity) first row:',np.round(Bc_id[0],4))
