"""Stage 9: n=2 constructive check for the FULL Clifford group K=<H~,Sp>.

Local commutant Comm(K) = C^3, spanned by the three Sp orbit indicators
O_0 (zero, size 1), O_1 (primitive, size 12), O_2 (order-2, size 3).
Global: the 9 coloring idempotents E_c = O_{c1} (x) O_{c2}, and the 6
S2-orbit sums.  Verify: orthogonality, invariance under K on each site and
the swap, commutativity, rank 6 (= C(9,2)).
"""
import numpy as np, itertools

def build_H():
    X4=np.array([[1 if (a+1)%4==b else 0 for b in range(4)] for a in range(4)],dtype=complex)
    Z4=np.diag([1,1j,-1,-1j]).astype(complex)
    labels=[(a,b) for a in range(4) for b in range(4)]
    Pm={(a,b):np.linalg.matrix_power(X4,a)@np.linalg.matrix_power(Z4,b) for a,b in labels}
    def monomial(U):
        M=np.zeros((16,16),dtype=complex)
        for ia,lab in enumerate(labels):
            C=U@Pm[lab]@U.conj().T; best=None
            for ib,lab2 in enumerate(labels):
                cc=np.trace(Pm[lab2].conj().T@C)/4
                d=np.linalg.norm(C-cc*Pm[lab2])
                if best is None or d<best[0]: best=(d,ib,cc)
            M[best[1],ia]=best[2]
        return M
    w4=1j; F=np.array([[w4**(a*b) for b in range(4)] for a in range(4)],dtype=complex)/2
    return [monomial(U) for U in (F,Z4,X4)]

def det(A): return (A[0][0]*A[1][1]-A[0][1]*A[1][0])%4
def mm(A,B): return tuple(tuple(sum(A[i][k]*B[k][j] for k in range(2))%4 for j in range(2)) for i in range(2))
J=((0,1),(3,0))
def is_sp(A):
    AT=tuple(zip(*A)); return mm(mm(AT,J),A)==tuple(tuple(x%4 for x in r) for r in J)
labels=[(a,b) for a in range(4) for b in range(4)]
gl=[((a,b),(c,d)) for a,b,c,d in itertools.product(range(4),repeat=4) if det(((a,b),(c,d)))%2==1]
Sp=[A for A in gl if is_sp(A)]
def act(A,v): return ((A[0][0]*v[0]+A[0][1]*v[1])%4,(A[1][0]*v[0]+A[1][1]*v[1])%4)
SpP=[]
for A in Sp:
    M=np.zeros((16,16),dtype=complex)
    for ia,lab in enumerate(labels): M[labels.index(act(A,lab)),ia]=1.0
    SpP.append(M)
gens=build_H()+SpP
# three orbit indicators
seen=set(); O=[]
for a in range(16):
    if a in seen: continue
    o=frozenset(labels.index(act(G,labels[a])) for G in Sp)
    seen|=set(o)
    D=np.zeros((16,16),dtype=complex)
    for a2 in o: D[a2,a2]=1
    O.append(D)
print('orbit sizes',[int(np.trace(D).real) for D in O])
print('O_r orthogonality',max(np.linalg.norm(O[r]@O[s]-(O[r] if r==s else 0)) for r in range(3) for s in range(3)))
print('sum O = I',np.linalg.norm(sum(O)-np.eye(16)))
print('commute with all',max(np.linalg.norm(g@D-D@g) for g in gens for D in O))
# n=2
cols=list(itertools.product(range(3),repeat=2))
E=[np.kron(O[c[0]],O[c[1]]) for c in cols]
print('E_c orthogonality',max(np.linalg.norm(E[i]@E[j]-(E[i] if i==j else 0)) for i in range(9) for j in range(9)))
# invariance under K^2
inv=0.0
for g in gens:
    for c in E:
        inv=max(inv,np.linalg.norm(np.kron(g,np.eye(16))@c-c@np.kron(g,np.eye(16))),
                np.linalg.norm(np.kron(np.eye(16),g)@c-c@np.kron(np.eye(16),g)))
print('E_c invariance under K^2:',inv)
S=np.zeros((256,256),dtype=complex)
for a in range(16):
    for b in range(16): S[a*16+b,b*16+a]=1
orb2={}
for c in cols:
    key=frozenset([c,(c[1],c[0])]); orb2.setdefault(key,[]).append(c)
EO=[sum(E[cols.index(c)] for c in cs) for cs in orb2.values()]
print('number of S2 orbits on [3]^2:',len(EO),' expected',6)
print('orbit sums orthogonality',max(np.linalg.norm(EO[i]@EO[j]-(EO[i] if i==j else 0)) for i in range(6) for j in range(6)))
print('commutators',max(np.linalg.norm(EO[i]@EO[j]-EO[j]@EO[i]) for i in range(6) for j in range(6)))
print('swap invariance',max(np.linalg.norm(S@e@S-e) for e in EO))
print('rank',np.linalg.matrix_rank(np.array([e.ravel() for e in EO])))
