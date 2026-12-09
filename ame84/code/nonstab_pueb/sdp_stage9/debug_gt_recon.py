"""Debug the structure-constant reconstruction on a single pair."""
import numpy as np, scipy.sparse as sp
Cst=np.load('gt_Cst.npy')
# rebuild Eorb exactly as in the gt script
import itertools
from collections import defaultdict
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
keys=sorted(groups.keys()); O=len(keys)
E=[sp.lil_matrix((256,256)) for _ in range(O)]
for oi,k in enumerate(keys):
    for (ia,ib) in groups[k]: E[oi][ia,ib]=1.0
E=[e.tocsr() for e in E]
orbit_id=np.zeros((256,256),dtype=np.int16)
for oi,k in enumerate(keys):
    for (ia,ib) in groups[k]: orbit_id[ia,ib]=oi
for (i,j) in [(0,0),(0,1),(7,10)]:
    P=(E[i]@E[j]).toarray()
    R=sum(Cst[i,j,k]*E[k] for k in range(O))
    R=R.toarray() if sp.issparse(R) else R
    print(i,j,'max |P|',np.max(np.abs(P)),'err',np.max(np.abs(R-P)),
          'nonzero P',np.count_nonzero(P),'nonzero R',np.count_nonzero(R))
    # check bincount accumulation directly
    Pp=(E[i]@E[j]).tocoo()
    c=np.bincount(orbit_id[Pp.row,Pp.col],weights=Pp.data,minlength=O)
    print('   Cst row max diff:',np.max(np.abs(c-Cst[i,j])),
          'sum c',c.sum(),'sum P',Pp.data.sum())
