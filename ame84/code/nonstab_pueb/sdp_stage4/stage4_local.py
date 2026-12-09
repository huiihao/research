"""Stage 4: local Sp(2,Z4) module, orbital algebra, Clifford phases."""
import numpy as np, itertools
from collections import Counter
X=np.array([[1 if (a+1)%4==b else 0 for b in range(4)] for a in range(4)],dtype=complex)
Z=np.diag([1,1j,-1,-1j]).astype(complex)
labels=[(a,b) for a in range(4) for b in range(4)]
lab_idx={l:i for i,l in enumerate(labels)}
Pmat={(a,b):np.linalg.matrix_power(X,a)@np.linalg.matrix_power(Z,b) for a,b in labels}
def det(A): return (A[0][0]*A[1][1]-A[0][1]*A[1][0])%4
gl=[]
for a,b,c,d in itertools.product(range(4),repeat=4):
    A=((a,b),(c,d))
    if det(A)%2==1: gl.append(A)
J=((0,1),(3,0))
def mm(A,B): return tuple(tuple(sum(A[i][k]*B[k][j] for k in range(2))%4 for j in range(2)) for i in range(2))
def is_sp(A):
    AT=tuple(zip(*A)); return mm(mm(AT,J),A)==tuple(tuple(x%4 for x in r) for r in J)
sp=[A for A in gl if is_sp(A)]
def act(A,v): return ((A[0][0]*v[0]+A[0][1]*v[1])%4,(A[1][0]*v[0]+A[1][1]*v[1])%4)
# orbitals on pairs of labels
seen=set(); orbitals=[]
for a in labels:
    for b in labels:
        if (a,b) in seen: continue
        orb=set()
        for S in sp:
            A,B=act(S,a),act(S,b); orb.add((A,B))
        seen|=orb; orbitals.append(orb)
print('number of local Sp orbitals on label pairs:',len(orbitals))
# centralizer algebra: orbital matrices
Ams=[]
for orb in orbitals:
    M=np.zeros((16,16))
    for (a,b) in orb: M[lab_idx[a],lab_idx[b]]=1.0
    Ams.append(M)
# random combination, eigenvalue multiplicities -> block sizes n_i
rng=np.random.default_rng(0)
R=sum(rng.standard_normal()*M for M in Ams)
ev=np.linalg.eigvalsh((R+R.T)/2)
ev=np.round(ev,8); cnt=Counter(ev)
print('eigenvalue multiplicities of a generic centralizer element:',sorted(cnt.values(),reverse=True))
print('sum of squares of multiplicities:',sum(v*v for v in cnt.values()))
# local permutation character / fixed points
char=[]
for S in sp:
    fixed=sum(1 for l in labels if act(S,l)==l)
    char.append(fixed)
print('permutation character values distribution:',Counter(char))
# Clifford action with phases: generators F and S_gate
w=1j
F=np.array([[w**(a*b) for b in range(4)] for a in range(4)],dtype=complex)/2
Sg=np.diag([1,1j,-1,-1j]).astype(complex)  # = Z (already Pauli); use P=diag(1,i,-1,-i)? try non-Pauli phase gate
Pg=np.diag([1,1j,1,1j]).astype(complex)   # placeholder
def clifford_action(U):
    out=[]
    for lab in labels:
        M=U@Pmat[lab]@U.conj().T
        best=None
        for lab2 in labels:
            c=np.trace(Pmat[lab2].conj().T@M)/4
            d=np.linalg.norm(M-c*Pmat[lab2])
            if best is None or d<best[0]: best=(d,lab2,c)
        out.append(best)
    return out
for nm,U in [('F',F),('Z',Z)]:
    oa=clifford_action(U)
    print(f'{nm}: max residual {max(d for d,_,_ in oa):.2e}; phases {Counter(round(np.angle(c)/(np.pi/2))%4 for _,_,c in oa)}')
    print('   label map:',[ (labels[i],lab2) for i,(d,lab2,c) in enumerate(oa)][:6])
