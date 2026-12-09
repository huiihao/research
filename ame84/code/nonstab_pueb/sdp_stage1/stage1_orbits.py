"""Stage 1: local Hermitian generators and Sp(2,Z4) pair-orbit basis.

Local Weyl labels (a,b) in Z4^2, P(a,b)=X^a Z^b (4x4); Hermitian generators
   E1=(P+P^dag)/2,  E2=(P-P^dag)/(2i).
Sp(2,Z4) acts on labels; the Hermitian pair (E1,E2) rotates by the Clifford
phase (E1,E2) -> R(k pi/2)(E1',E2').  Orbit invariants of a local pair (a,b):
   a==0, b==0, a==b, symplectic product B(a,b) mod 4, 2-torsion data.
"""
import numpy as np, itertools
from math import comb
from collections import Counter, defaultdict

X=np.array([[1 if (a+1)%4==b else 0 for b in range(4)] for a in range(4)],dtype=complex)
Z=np.diag([1,1j,-1,-1j]).astype(complex)
labels=[(a,b) for a in range(4) for b in range(4)]
Pmat={(a,b):np.linalg.matrix_power(X,a)@np.linalg.matrix_power(Z,b) for a,b in labels}
def herm_parts(lab):
    P=Pmat[lab]; Pdag=P.conj().T
    E1=(P+Pdag)/2; E2=(P-Pdag)/(2j)
    return E1,E2
# nonzero Hermitian generators
nz=[]
for lab in labels:
    E1,E2=herm_parts(lab)
    if np.linalg.norm(E1)>1e-12: nz.append(('E1',lab))
    if np.linalg.norm(E2)>1e-12: nz.append(('E2',lab))
print('labels',len(labels),'nonzero Hermitian generators',len(nz),'by label',Counter(lab for _,lab in nz))

def det(A): return (A[0][0]*A[1][1]-A[0][1]*A[1][0])%4
gl=[]
for a,b,c,d in itertools.product(range(4),repeat=4):
    A=((a,b),(c,d))
    if det(A)%2==1: gl.append(A)
J=((0,1),(3,0))
def mm(A,B):
    return tuple(tuple(sum(A[i][k]*B[k][j] for k in range(2))%4 for j in range(2)) for i in range(2))
def is_sp(A):
    AT=tuple(zip(*A))
    return mm(mm(AT,J),A)==tuple(tuple(x%4 for x in r) for r in J)
sp=[A for A in gl if is_sp(A)]
print('|GL|',len(gl),'|Sp|',len(sp))

def act(A,v): return ((A[0][0]*v[0]+A[0][1]*v[1])%4,(A[1][0]*v[0]+A[1][1]*v[1])%4)
def Bform(v,w): return (v[0]*w[1]-v[1]*w[0])%4

def orbits(elems,group,action):
    elems=list(elems); seen=set(); out=[]
    for x in elems:
        if x in seen: continue
        orb=set(action(g,x) for g in group); seen|=orb; out.append(sorted(orb))
    return out

for name,G in [('Sp',sp),('GL',gl)]:
    po=orbits([(a,b) for a in labels for b in labels],G,lambda g,p:(act(g,p[0]),act(g,p[1])))
    print(f'{name}: |pair orbits| = {len(po)}; sizes {sorted(Counter(len(o) for o in po).items())}')
    if name=='Sp':
        print('Sp pair-orbit invariants:')
        rows=[]
        for orb in po:
            a,b=orb[0]
            inv=(a==(0,0), b==(0,0), a==b, Bform(a,b), tuple(sorted((v[0]%2,v[1]%2) for v in (a,b))))
            rows.append((inv,len(orb),a,b))
        for r in rows: print('  ',r)
        np.save('sp_pair_orbits.npy',np.array([len(o) for o in po]))
    d=len(po)
    for n in (7,8):
        print(f'  {name} multisets length {n}: C({n+d-1},{d-1}) = {comb(n+d-1,d-1):,}')
