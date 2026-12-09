"""n=2 ground-truth Wedderburn decomposition of the orbital algebra A
(dim 136), computed numerically from the orbital matrices.

Stage 1: structure constants Cst[i,j,k] with E_i E_j = sum_k Cst[i,j,k] E_k.
Stage 2: center (17-dim) and minimal central idempotents.
Stage 3: components, block sizes, and block matrices for selected orbitals.
"""
import numpy as np, itertools, time
from collections import defaultdict
import scipy.sparse as sp

t0=time.time()
# ---------- group and local orbital types (all 48 Sp perms) ----------
def det(A): return (A[0][0]*A[1][1]-A[0][1]*A[1][0])%4
def mm(A,B): return tuple(tuple(sum(A[i][k]*B[k][j] for k in range(2))%4 for j in range(2)) for i in range(2))
J=((0,1),(3,0))
def is_sp(A):
    AT=tuple(zip(*A)); return mm(mm(AT,J),A)==tuple(tuple(x%4 for x in r) for r in J)
labels=[(a,b) for a in range(4) for b in range(4)]
li={l:i for i,l in enumerate(labels)}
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
print('local types:',len(lorbits),'sizes',sorted(len(o) for o in lorbits),flush=True)

X=[tuple(int(v) for v in A) for A in itertools.product(range(4),repeat=4)]
groups=defaultdict(list)
for ia,A in enumerate(X):
    for ib,B_ in enumerate(X):
        tt=[ltype[((A[2*s],A[2*s+1]),(B_[2*s],B_[2*s+1]))] for s in range(2)]
        groups[tuple(sorted(tt))].append((ia,ib))
keys=sorted(groups.keys()); O=len(keys)
print('orbitals:',O,flush=True)
Eorb=[]
for k in keys:
    M=sp.lil_matrix((256,256))
    for (ia,ib) in groups[k]: M[ia,ib]=1.0
    Eorb.append(M.tocsr())
orbit_id=np.zeros((256,256),dtype=np.int16)
for oi,k in enumerate(keys):
    for (ia,ib) in groups[k]: orbit_id[ia,ib]=oi

# ---------- structure constants ----------
orbit_sizes=np.array([len(groups[k]) for k in keys],dtype=float)
Cst=np.zeros((O,O,O),dtype=float)
for i in range(O):
    Ei=Eorb[i]
    for j in range(O):
        P=(Ei@Eorb[j]).tocoo()
        if P.nnz==0: continue
        ids=orbit_id[P.row,P.col]
        Cst[i,j]=np.bincount(ids,weights=P.data,minlength=O)/orbit_sizes
    if i%20==0: print('  row',i,'t',round(time.time()-t0,1),flush=True)
err=max(np.linalg.norm(sum(Cst[i,j,k]*Eorb[k] for k in range(O))-(Eorb[i]@Eorb[j]).toarray())
        for i in range(0,O,25) for j in range(0,O,25))
print('structure-constant reconstruction error (sampled):',err,flush=True)

# ---------- center ----------
# condition: sum_i c_i (Cst[i,j,k]-Cst[j,i,k]) = 0 for all j,k
Mcon=np.zeros((O*O,O))
for j in range(O):
    for k in range(O):
        Mcon[j*O+k]=Cst[:,j,k]-Cst[j,:,k]
Uc,Sc,Vhc=np.linalg.svd(Mcon,full_matrices=False)
rank=int(np.sum(Sc>1e-8))
Zb=Vhc[rank:].conj().T  # O x mZ
mZ=Zb.shape[1]
print('center dimension:',mZ,' (expected 17)',flush=True)
np.save('gt_Cst.npy',Cst); np.save('gt_Zb.npy',Zb)
print('saved; time',round(time.time()-t0,1))
