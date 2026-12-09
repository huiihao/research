"""Independent reproduction of the n=2 ground truth for the embedding test.

G = Sp(2,Z4) wr S2 acting on X = [16]^2 (4 ququart labels per site pair).
Orbits of G on X x X: 136 (multisets of 2 local Sp pair types).
Build the 136 orbital matrices E_O (256x256), find the center dimension of the
orbital algebra (must be 17), and diagonalise a generic M0 = sum c_O E_O to get
the eigenvalue-multiplicity histogram (target {1:9,4:10,6:9,9:3,12:6,18:3}).
"""
import numpy as np, itertools
from collections import defaultdict

# Sp perms on 16 labels
def det(A): return (A[0][0]*A[1][1]-A[0][1]*A[1][0])%4
def mm(A,B): return tuple(tuple(sum(A[i][k]*B[k][j] for k in range(2))%4 for j in range(2)) for i in range(2))
J=((0,1),(3,0))
def is_sp(A):
    AT=tuple(zip(*A)); return mm(mm(AT,J),A)==tuple(tuple(x%4 for x in r) for r in J)
labels=[(a,b) for a in range(4) for b in range(4)]
li={l:i for i,l in enumerate(labels)}
Sp=[]
for a,b,c,d in itertools.product(range(4),repeat=4):
    A=((a,b),(c,d))
    if det(A)%2==1 and is_sp(A): Sp.append(A)
def act(A,v): return ((A[0][0]*v[0]+A[0][1]*v[1])%4,(A[1][0]*v[0]+A[1][1]*v[1])%4)
# local pair orbits (16)
seen=set(); lorbits=[]
for a in labels:
    for b in labels:
        if (a,b) in seen: continue
        o=set((act(S,a),act(S,b)) for S in Sp); seen|=o; lorbits.append(sorted(o))
ltype={}
for t,o in enumerate(lorbits):
    for p in o: ltype[p]=t
print('local pair orbits:',len(lorbits))
N=16  # per-site labels
X=[tuple(int(v) for v in A) for A in itertools.product(range(4),repeat=4)]  # A=(a1,b1,a2,b2)
# group global pairs (A,B) by multiset of local types
groups=defaultdict(list)
for ia,A in enumerate(X):
    for ib,B in enumerate(X):
        t=[ltype[((A[2*s],A[2*s+1]),(B[2*s],B[2*s+1]))] for s in range(2)]
        key=tuple(sorted(t))
        groups[key].append((ia,ib))
print('global pair orbits:',len(groups),' total pairs:',sum(len(v) for v in groups.values()))
keys=list(groups.keys()); O=len(keys)
# orbital matrices (real, 0/1)
E=np.zeros((O,256,256),dtype=float)
for oi,k in enumerate(keys):
    for (ia,ib) in groups[k]: E[oi,ia,ib]=1.0
print('orbital matrices built:',E.shape, ' memory MB:',E.nbytes/1e6)
# random M0 and center via random functionals
rng=np.random.default_rng(0)
c=rng.standard_normal(O)
M0=np.einsum('o,oij->ij',c,E)
# center: [M0,E_P]=0; sample S functionals (u,v)
S=300
U=rng.standard_normal((S,256)); V=rng.standard_normal((S,256))
# precompute (E_o^T u_s) and (E_o v_s)
ETu=np.einsum('oji,sj->osi',E,U)
Ev =np.einsum('oij,sj->osi',E,V)
rows=[]
for p in range(O):
    EPv=np.einsum('ij,sj->si',E[p],V)
    EPu=np.einsum('ji,sj->si',E[p],U)
    r=np.einsum('osi,si->os',ETu,EPv)-np.einsum('osi,si->os',Ev,EPu)
    rows.append(r.T.reshape(S,O))
Amat=np.vstack(rows)
Uu,Sv,Vh=np.linalg.svd(Amat)
tol=1e-8; rank=int(np.sum(Sv>tol)); cen=Vh[rank:].conj().T
print('center linear system',Amat.shape,'rank',rank,'center dimension',cen.shape[1],' expected 17')
# generic element of A, diagonalise, histogram of eigenvalue multiplicities
M=rng.standard_normal(O)
Mmat=np.einsum('o,oij->ij',M,E)
w=np.linalg.eigvals(Mmat)
# group complex eigenvalues by (re,im) rounded
key=np.round(np.stack([w.real,w.imag],axis=1),6)
vals,cnts=np.unique(key,axis=0,return_counts=True)
hist=defaultdict(int)
for cc in cnts: hist[int(cc)]+=1
print('eigenvalue-multiplicity histogram {multiplicity: number of eigenvalues}:',dict(sorted(hist.items())))
print('total dimension check:',sum(k*v for k,v in hist.items()))
print('expected: {1:9,4:10,6:9,9:3,12:6,18:3}')
