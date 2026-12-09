"""Stage 9: the commutant of the full Clifford group K=<H~,Sp> on W=C^16.

The SDP is invariant under the whole Clifford group.  Comm(K) is the
intersection Comm(H~) ∩ Comm(Sp).  We solve [M,g]=0 for the generators
(3 monomial generators of H~ and the 48 Sp permutations) and get the exact
local invariant algebra.  Then the global algebra is Comm(K wr S7).
"""
import numpy as np, itertools

def build_H_gens():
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
gens=build_H_gens()+SpP
ng=len(gens)
# linear map vec(M) -> vec([M,g]) for all generators; unknown vec(M) in C^256
rows=[]
for g in gens:
    # vec(M g - g M) = ((g^T x I) - (I x g)) vec(M), column-major vec
    L=np.kron(g.T,np.eye(16))-np.kron(np.eye(16),g)
    rows.append(L)
A=np.vstack(rows)
U,S,Vh=np.linalg.svd(A,full_matrices=False)
tol=1e-9
rank=int(np.sum(S>tol))
null=Vh[rank:].conj().T   # columns = nullspace basis
print('constraint matrix',A.shape,'rank',rank,'nullity',null.shape[1])
# check the nullspace is spanned by the three Sp label-orbit indicators
def orbit_indicators():
    # Sp orbits on labels
    seen=set(); inds=[]
    for a in range(16):
        if a in seen: continue
        o=frozenset(labels.index(act(G,labels[a])) for G in Sp)
        seen|=set(o)
        D=np.zeros((16,16),dtype=complex)
        for a2 in o: D[a2,a2]=1
        inds.append(D)
    return inds
inds=orbit_indicators()
print('Sp orbits sizes:',[int(np.trace(D).real) for D in inds])
# express nullspace vectors in the span of the indicators
B=np.array([D.ravel() for D in inds]).T  # 256 x 3
# project each null basis vector onto span(B) and measure residual
Q,_=np.linalg.qr(B)
resid=max(np.linalg.norm(n-Q@(Q.conj().T@n)) for n in null.T)
print('nullspace dimension:',null.shape[1],' residual off span(Sp orbit indicators):',resid)
print('indicators mutually orthogonal:',max(np.linalg.norm(inds[i]@inds[j]-(inds[i] if i==j else 0)) for i in range(len(inds)) for j in range(len(inds))))
print('sum indicators = I:',np.linalg.norm(sum(inds)-np.eye(16)))
# also verify the local decomposition dimensions (orbit sizes) and global count
from math import comb
print('local invariant algebra dimension =',null.shape[1],' (Sp orbit sizes =',[int(np.trace(D).real) for D in inds],')')
print('global full-Clifford commutant dim = C(3+7-1,7) =',comb(9,7))
print('(by multiplicity-free decomposition W = 3 irreps with dims 1,3,12; S7-invariants of (C^3)^tensor7)')
