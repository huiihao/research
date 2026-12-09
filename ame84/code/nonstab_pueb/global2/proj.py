"""Exact projections for the 4-uniform rank-64 subspace manifold.

A rank-64 projector P on (C^4)^otimes5 is 4-uniform iff for every party i
   Tr_i P = I_256 / 4      (trace out party i, leaving 4 parties).
Let T(P) = sum_i (Tr_i P) (x) I_i.  On a Pauli product g = g_1...g_5,
   Tr_i g = 0 if g_i != I,  else g;   hence  T(g) = (5 - wt(g)) g.
So T is diagonal in the Pauli basis with eigenvalue 5-wt.  The affine set
   A = {P : Tr_i P = I_256/4} = I/16 + span{weight-5 Pauli products},
and the orthogonal projection is the exact weight-5 filter
   Proj_A(P) = I/16 + P_wt5.

Rank-64 projector projection: Proj_R(P) = projector onto top-64 eigenvectors.
Alternating projections (AP): P <- Proj_R(Proj_A(P)).
Difference map (Douglas-Rachford): z <- z + beta(Proj_R(Proj_A(z)) - Proj_A(z)).
"""
import numpy as np
from scipy.linalg import eigh

d=4; n=5; DIM=d**n; RANK=64
X=np.array([[1 if (a+1)%4==b else 0 for b in range(4)] for a in range(4)],dtype=complex)
Z=np.diag([1,1j,-1,-1j]).astype(complex)
Weyl=[np.linalg.matrix_power(X,a)@np.linalg.matrix_power(Z,b) for a in range(4) for b in range(4)]
# T: vec(M) -> pauli coeffs, p_ab = Tr(W_ab^dag M)/4
Tmat=np.zeros((16,16),dtype=complex)
Wmat=np.zeros((16,16),dtype=complex)
for a in range(4):
    for b in range(4):
        idx=a*4+b
        Tmat[idx,:]=Weyl[idx].conj().reshape(-1)/4.0
        Wmat[:,idx]=Weyl[idx].reshape(-1)
print('Wmat @ Tmat = I ?',np.linalg.norm(Wmat@Tmat-np.eye(16)))
perm=[0,5,1,6,2,7,3,8,4,9]; invperm=list(np.argsort(perm))

def pauli_coeffs(P):
    C=P.reshape((4,)*10).transpose(perm).reshape((16,)*5)
    for p in range(5):
        C=np.moveaxis(C,p,0)
        C=np.tensordot(Tmat,C,axes=([1],[0]))
        C=np.moveaxis(C,0,p)
    return C

def from_coeffs(C):
    C=C.copy()
    for p in range(5):
        C=np.moveaxis(C,p,0)
        C=np.tensordot(Wmat,C,axes=([1],[0]))
        C=np.moveaxis(C,0,p)
    return C.reshape((4,)*10).transpose(invperm).reshape(DIM,DIM)

# weight mask: index 0 on each party is the identity
g=np.arange(16)
nonid=(g!=0)
mask=np.einsum('i,j,k,l,m->ijklm',nonid.astype(float),nonid.astype(float),
               nonid.astype(float),nonid.astype(float),nonid.astype(float))

def proj_A(P):
    C=pauli_coeffs(P)
    Cf=C*mask
    Cf[0,0,0,0,0]=1.0/16.0
    return from_coeffs(Cf)

def proj_R(P):
    P=(P+P.conj().T)/2
    w,V=eigh(P,subset_by_index=[DIM-RANK,DIM-1])
    return V@V.conj().T

def constraint_loss(P):
    # ||P - Proj_A(P)||_F^2
    return float(np.linalg.norm(P-proj_A(P))**2)

def proj_R_loss(P):
    # distance of P to the rank-64 projector manifold (top-64 truncation)
    P=(P+P.conj().T)/2
    w=np.linalg.eigvalsh(P)
    wtop=w[DIM-RANK:]
    return float(np.sum((wtop-1)**2)+np.sum(w[:DIM-RANK]**2))
