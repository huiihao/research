"""Check whether the product E_i E_j is constant on G-orbits of pairs."""
import numpy as np, itertools
from collections import defaultdict
import scipy.sparse as sp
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
Pm=[]
for A in Sp:
    M=np.zeros((16,16))
    for ia,lab in enumerate(labels): M[li[act(A,lab)],ia]=1.0
    Pm.append(M)
# generators of G on letters, for commutation check
gens=[]
for M in [Pm[0],Pm[1],Pm[2]]:
    gens.append(('s1',M))
    gens.append(('s2',M))
swap=np.zeros((16,16))
for a in range(16):
    for b in range(16): swap[a*0+b if False else 0,0]=0.0
# build full letter-space permutation matrices for site1/site2 using a few generators
def site_perm(p,site):
    M=np.zeros((256,256))
    letters=[(a,b) for a in range(16) for b in range(16)]
    idx={L:i for i,L in enumerate(letters)}
    for i,L in enumerate(letters):
        L2=(p[L[0]],L[1]) if site==1 else (L[0],p[L[1]])
        M[idx[L2],i]=1.0
    return M
sw=np.zeros((256,256)); letters=[(a,b) for a in range(16) for b in range(16)]; idx={L:i for i,L in enumerate(letters)}
for i,L in enumerate(letters): sw[idx[(L[1],L[0])],i]=1.0
gens=[]
for A in [Sp[0],Sp[1],Sp[2]]:
    p=[li[act(A,l)] for l in labels]
    gens.append(site_perm(p,1)); gens.append(site_perm(p,2))
gens.append(sw)
# local orbits and E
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
i,j=0,1
P=(E[i]@E[j]).toarray()
# commutation with generators
comm=max(np.max(np.abs(g@P-P@g)) for g in gens)
print('commutator with generators:',comm)
# on-orbit constancy
err=0.0; details=[]
for oi,k in enumerate(keys):
    vals=[]
    for (ia,ib) in groups[k]: vals.append(P[ia,ib])
    vals=np.array(vals)
    if len(vals)>1:
        v=vals.max()-vals.min()
        if v>1e-9: details.append((oi,len(vals),v))
        err=max(err,v)
print('max within-orbit range:',err,' failing orbits:',len(details))
print('first failing:',details[:5])
