"""Correct AME(4,4) control: |x,y,x+y,x+alpha y> (orthogonal Latin squares).

Re-run (i) all 2-party marginals, (ii) the pure-code zeros of
Gamma_{AB}=chi_A^* chi_B <E_A E_B^dag> for weight-relevant pairs, and
(iii) the Gamma permutation covariance under a local Clifford.
"""
import numpy as np, itertools

X4=np.array([[1 if (a+1)%4==b else 0 for b in range(4)] for a in range(4)],dtype=complex)
Z4=np.diag([1,1j,-1,-1j]).astype(complex)
labels=[(a,b) for a in range(4) for b in range(4)]
Pm={(a,b):np.linalg.matrix_power(X4,a)@np.linalg.matrix_power(Z4,b) for a,b in labels}

mul_alpha=[0,2,3,1]
def addf(x,y): return x^y
psi=np.zeros(256,dtype=complex)
for x in range(4):
    for y in range(4):
        psi[((x*4+y)*4+addf(x,y))*4+addf(x,mul_alpha[y])]=0.25

def Eop(A):
    M=np.array([[1.0+0j]])
    for s in range(4): M=np.kron(M,Pm[(A[2*s],A[2*s+1])])
    return M
def wt(A): return sum(1 for s in range(4) if (A[2*s],A[2*s+1])!=(0,0))
def sub(A,B): return tuple((A[i]-B[i])%4 for i in range(8))

rng=np.random.default_rng(5)
delta=3
tot=cnt=0; maxv=0.0
for _ in range(4000):
    A=tuple(int(rng.integers(4)) for _ in range(8))
    B=tuple(int(rng.integers(4)) for _ in range(8))
    wa,wb,wd=wt(A),wt(B),wt(sub(A,B))
    if not ((0<wa<delta) or (0<wb<delta) or (0<wd<delta)): continue
    tot+=1
    EA=Eop(A); EB=Eop(B)
    chiA=np.vdot(psi,EA@psi); chiB=np.vdot(psi,EB@psi)
    Gam=np.conj(chiA)*chiB*np.vdot(psi,EA@(EB.conj().T@psi))
    if abs(Gam)>1e-10:
        cnt+=1; maxv=max(maxv,abs(Gam))
print('pure zeros: forbidden pairs',tot,'nonzero',cnt,'max|Gamma|',maxv)

# covariance under a local Clifford on site 0
Z=np.diag([1,1j,-1,-1j]).astype(complex)
F=np.array([[1j**(a*b) for b in range(4)] for a in range(4)],dtype=complex)/2
U=F  # Fourier Clifford
def Uloc(state,U): return np.kron(np.kron(U,np.eye(4)),np.kron(np.eye(4),np.eye(4)))@state
def chi_of(state,A): return np.vdot(state,Eop(A)@state)
def gamma_of(state,A,B):
    EA=Eop(A); EB=Eop(B)
    return np.conj(chi_of(state,A))*chi_of(state,B)*np.vdot(state,EA@(EB.conj().T@state))
# permutation part of U: U Pm[l] U^dag = phi Pm[perm[l]]
def monomial(U):
    perm=np.zeros(16,dtype=int); ph=np.zeros(16,dtype=complex)
    for ia,lab in enumerate(labels):
        C=U@Pm[lab]@U.conj().T; best=None
        for ib,lab2 in enumerate(labels):
            cc=np.trace(Pm[lab2].conj().T@C)/4; d=np.linalg.norm(C-cc*Pm[lab2])
            if best is None or d<best[0]: best=(d,ib,cc)
        perm[ia]=best[1]; ph[ia]=best[2]
    return perm,ph
perm,ph=monomial(U); perminv=np.argsort(perm)
psi2=Uloc(psi,U)
def Sinv(A):
    l0=(A[0],A[1])
    return tuple(labels[perminv[labels.index(l0)]])+tuple(A[2:])
err=0.0
for _ in range(30):
    A=tuple(int(rng.integers(4)) for _ in range(8))
    B=tuple(int(rng.integers(4)) for _ in range(8))
    err=max(err,abs(gamma_of(psi2,A,B)-gamma_of(psi,Sinv(A),Sinv(B))))
print('Gamma permutation covariance max error (30 random pairs):',err)
