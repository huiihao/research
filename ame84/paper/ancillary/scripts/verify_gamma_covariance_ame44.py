"""Verify the Gamma covariance law on the genuine AME(4,4) state (n=4 ququarts,
256-dimensional), random letter pairs, local Clifford on site 0.

Gamma_{AB} = chi_A^* chi_B <E_A E_B^dag>, E_A = tensor of Weyl ops on 4 sites.
Claim: Gamma'_{AB} = Gamma_{S^{-1}A, S^{-1}B} with S the permutation part of the
local Clifford, no phases.
"""
import numpy as np, itertools

X4=np.array([[1 if (a+1)%4==b else 0 for b in range(4)] for a in range(4)],dtype=complex)
Z4=np.diag([1,1j,-1,-1j]).astype(complex)
labels=[(a,b) for a in range(4) for b in range(4)]
Pm={(a,b):np.linalg.matrix_power(X4,a)@np.linalg.matrix_power(Z4,b) for a,b in labels}

def monomial(U):
    M=np.zeros((16,16),dtype=complex); perm=np.zeros(16,dtype=int); ph=np.zeros(16,dtype=complex)
    for ia,lab in enumerate(labels):
        C=U@Pm[lab]@U.conj().T; best=None
        for ib,lab2 in enumerate(labels):
            cc=np.trace(Pm[lab2].conj().T@C)/4
            d=np.linalg.norm(C-cc*Pm[lab2])
            if best is None or d<best[0]: best=(d,ib,cc)
        d,ib,cc=best; M[ib,ia]=cc; perm[ia]=ib; ph[ia]=cc
    return M,perm,ph
w4=1j; F=np.array([[w4**(a*b) for b in range(4)] for a in range(4)],dtype=complex)/2
def keym(M): return tuple((round(z.real,8),round(z.imag,8)) for z in M.ravel())
def build_unitary_group():
    gens=[F,Z4,X4]; group={keym(np.eye(4,dtype=complex)):np.eye(4,dtype=complex)}; frontier=[np.eye(4,dtype=complex)]
    while frontier:
        new=[]
        for A in frontier:
            for B in gens:
                C=A@B; k=keym(C)
                if k not in group: group[k]=C; new.append(C)
        frontier=new
    return list(group.values())
H=build_unitary_group()

# AME(4,4) state
mul=[[0,0,0,0],[0,1,2,3],[0,2,3,1],[0,3,1,2]]
psi=np.zeros(256,dtype=complex)
for x in range(4):
    for y in range(4):
        psi[((x*4+y)*4+(x^y))*4+(x^mul[2][y])]=0.25

def Eops(A):
    M=np.array([[1.0+0j]])
    for s in range(4): M=np.kron(M,Pm[(A[2*s],A[2*s+1])])
    return M

def moment(state,A):
    return np.vdot(state,Eops(A)@state)

def gamma_entry(state,A,B):
    chiA=moment(state,A); chiB=moment(state,B)
    EA=Eops(A); EB=Eops(B)
    return np.conj(chiA)*chiB*np.vdot(state,EA@(EB.conj().T@state))

rng=np.random.default_rng(7)
U=H[rng.integers(len(H))]
M,perm,ph=monomial(U)
perminv=np.argsort(perm)
UI=np.kron(np.kron(U,np.eye(4)),np.kron(np.eye(4),np.eye(4)))  # site 0 only
psi2=UI@psi

def Sinv(A):
    l0=(A[0],A[1])
    return tuple(labels[perminv[labels.index(l0)]])+tuple(A[2:])

maxerr=0.0
for trial in range(40):
    A=tuple(int(rng.integers(4)) for _ in range(8))
    B=tuple(int(rng.integers(4)) for _ in range(8))
    lhs=gamma_entry(psi2,A,B)
    rhs=gamma_entry(psi,Sinv(A),Sinv(B))
    maxerr=max(maxerr,abs(lhs-rhs))
print('AME(4,4) Gamma permutation covariance max error (40 random pairs):',maxerr)
