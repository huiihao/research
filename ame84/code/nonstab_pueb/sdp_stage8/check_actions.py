"""Which symmetry acts on which object?

Two-ququart control (maximally entangled |Phi>), local Clifford U (x) I.

  Gamma_{AB} = chi_A^* chi_B <E_A E_B^dag>,   chi_A=<E_A>.
  G_{ab}     = <E_a^dag E_b>             (state Gram matrix).

Claim to test:
  Gamma' = P_S Gamma P_S^T   (permutation only, phases cancel);
  G'     = D_g G D_g^dag     (monomial conjugation, phases present).

We check by computing both objects before/after a random Clifford transform
and comparing with the permutation / monomial images.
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
    gens=[F,Z4,X4]
    group={keym(np.eye(4,dtype=complex)):np.eye(4,dtype=complex)}
    frontier=[np.eye(4,dtype=complex)]
    while frontier:
        new=[]
        for A in frontier:
            for B in gens:
                C=A@B; k=keym(C)
                if k not in group: group[k]=C; new.append(C)
        frontier=new
    return list(group.values())
H=build_unitary_group()

psi=np.zeros(16,dtype=complex)
for i in range(4): psi[i*4+i]=0.5

letters=list(itertools.product(range(4),repeat=4))
idx={A:i for i,A in enumerate(letters)}
Eops={A:np.kron(Pm[(A[0],A[1])],Pm[(A[2],A[3])]) for A in letters}

def moments(state):
    return {A:np.vdot(state,Eops[A]@state) for A in letters}

def gamma(state, chi):
    n=256; Gm=np.zeros((n,n),dtype=complex)
    for i,A in enumerate(letters):
        for j,B in enumerate(letters):
            Gm[i,j]=np.conj(chi[A])*chi[B]*np.vdot(state,Eops[A]@(Eops[B].conj().T@state))
    return Gm

def gram(state):
    n=256; Gm=np.zeros((n,n),dtype=complex)
    for i,A in enumerate(letters):
        vA=Eops[A]@state
        for j,B in enumerate(letters):
            Gm[i,j]=np.vdot(vA,Eops[B]@state)
    return Gm

chi=moments(psi); Gam=gamma(psi,chi); Grm=gram(psi)

rng=np.random.default_rng(3)
U=H[rng.integers(len(H))]
M,perm,ph=monomial(U)
psi2=np.kron(U,np.eye(4))@psi
chi2=moments(psi2); Gam2=gamma(psi2,chi2); Grm2=gram(psi2)

# U acts only on ququart 1: the 2-ququart letter A=(l1,l2) maps to
#   S(A) = (perm(l1), l2) with phase ph(l1); the covariance formulas use S^{-1}.
perminv=np.argsort(perm)
SAi={}
for A in letters:
    l1=(A[0],A[1])
    SAi[A]=(tuple(labels[perminv[labels.index(l1)]])+(A[2],A[3]))
perm_err=max(abs(Gam2[idx[A],idx[B]]-Gam[idx[SAi[A]],idx[SAi[B]]]) for A in letters for B in letters)
print('Gamma permutation covariance max error:',perm_err)
phase_err=max(abs(Gam2[idx[A],idx[B]]-Gam[idx[A],idx[B]]) for A in letters for B in letters)
print('Gamma NOT phase-conjugated (same entries) max dev:',phase_err)

# G phases: G'_{AB} =? ph_A conj(ph_B) G_{S^{-1}(A),S^{-1}(B)}
def monomial_action_2q(A):
    return SAi[A], ph[labels.index((A[0],A[1]))]
gerr=0.0
for A in letters:
    B,pa=monomial_action_2q(A)
    for B2 in letters:
        C,pb=monomial_action_2q(B2)
        gerr=max(gerr,abs(Grm2[idx[A],idx[B2]]-pa*np.conj(pb)*Grm[idx[B],idx[C]]))
print('G monomial-conjugation covariance max error:',gerr)
gerr2=max(abs(Grm2[idx[A],idx[B]]-Grm[idx[A],idx[B]]) for A in letters for B in letters)
print('G NOT permutation-only (same entries) max dev:',gerr2)


