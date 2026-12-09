"""Eq. 65 spot check on the correct AME(4,4) control.

For a pair of letters (A,B) (8-vectors in Z4^4 each), the Eq. 65 unordered
triple is {E_A^dag, E_B, omega E_A E_B^dag}, whose labels are {-A, B, A-B}
(sum zero mod 4).  The six permutations of the triple correspond to the pairs
   (A,B), (A,A-B), (-B,-A), (-B,A-B), (B-A,-A), (B-A,B).
Check Gamma equal across these six partners, computing Gamma directly from the
state (chi_A^* chi_B <E_A E_B^dag>) to avoid phase-convention errors.
"""
import numpy as np, itertools
rng=np.random.default_rng(3)

X4=np.array([[1 if (a+1)%4==b else 0 for b in range(4)] for a in range(4)],dtype=complex)
Z4=np.diag([1,1j,-1,-1j]).astype(complex)
labels=[(a,b) for a in range(4) for b in range(4)]
Pm={(a,b):np.linalg.matrix_power(X4,a)@np.linalg.matrix_power(Z4,b) for a,b in labels}
mul2=[0,2,3,1]
psi4=np.zeros((4,)*4,dtype=complex)
for x in range(4):
    for y in range(4):
        psi4[x,y,x^y,x^mul2[y]]=0.25
psi=psi4.reshape(-1)

def Eop(A):
    M=np.array([[1.0+0j]])
    for s in range(4): M=np.kron(M,Pm[(A[2*s],A[2*s+1])])
    return M
def chi(A):
    return np.vdot(psi,Eop(A)@psi)
def gamma(A,B):
    EA=Eop(A); EB=Eop(B)
    return np.conj(chi(A))*chi(B)*np.vdot(psi,EA@(EB.conj().T@psi))
def neg(A): return tuple((-A[i])%4 for i in range(8))
def sub(A,B): return tuple((A[i]-B[i])%4 for i in range(8))
def add(A,B): return tuple((A[i]+B[i])%4 for i in range(8))

maxerr=0.0; rel=0.0
for trial in range(40):
    A=tuple(int(rng.integers(4)) for _ in range(8))
    B=tuple(int(rng.integers(4)) for _ in range(8))
    C=sub(A,B)
    partners=[(A,B),(A,C),(neg(B),neg(A)),(neg(B),C),(sub(B,A),neg(A)),(sub(B,A),B)]
    g0=gamma(*partners[0])
    for (P,Q) in partners[1:]:
        g=gamma(P,Q)
        maxerr=max(maxerr,abs(g-g0))
        if abs(g0)>1e-6: rel=max(rel,abs(g-g0)/abs(g0))
print('Eq.65 six-partner Gamma equality: max abs error',maxerr,' max rel error',rel)
# also check A=B and zero cases
A=tuple(int(rng.integers(4)) for _ in range(8))
print('sample Gamma(A,A):',gamma(A,A))
