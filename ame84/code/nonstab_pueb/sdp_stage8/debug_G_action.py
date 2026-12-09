"""Debug the monomial conjugation convention for G_{AB}=<E_A^dag E_B>."""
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
rng=np.random.default_rng(3); U=H[rng.integers(len(H))]
M,perm,ph=monomial(U)
# verify single-site relation directly for all labels
err=0.0; errinv=0.0
for ia,lab in enumerate(labels):
    C=U@Pm[lab]@U.conj().T
    err=max(err,np.linalg.norm(C-ph[ia]*Pm[labels[perm[ia]]]))
    Ci=U.conj().T@Pm[lab]@U
    iinv=np.argsort(perm)[ia]
    errinv=max(errinv,np.linalg.norm(Ci-np.conj(ph[iinv])*Pm[labels[iinv]]))
print('single-site U P U^dag relation err:',err)
print('single-site U^dag P U relation err:',errinv)

psi=np.zeros(16,dtype=complex)
for i in range(4): psi[i*4+i]=0.5
def Eop(A): return np.kron(Pm[(A[0],A[1])],Pm[(A[2],A[3])])
def Gmat(state):
    return np.array([[np.vdot(Eop(A)@state,Eop(B)@state) for B in itertools.product(range(4),repeat=4)]
                     for A in itertools.product(range(4),repeat=4)])
psi2=np.kron(U,np.eye(4))@psi
G0=Gmat(psi); G1=Gmat(psi2)
letters=list(itertools.product(range(4),repeat=4)); idx={A:i for i,A in enumerate(letters)}
perminv=np.argsort(perm)
def Sinv(A):
    l1=(A[0],A[1]); return tuple(labels[perminv[labels.index(l1)]])+(A[2],A[3])
def phiA(A): return ph[perminv[labels.index((A[0],A[1]))]]
maxerr=0.0
for A in letters:
    for B in letters:
        lhs=G1[idx[A],idx[B]]
        rhs=phiA(A)*np.conj(phiA(B))*G0[idx[Sinv(A)],idx[Sinv(B)]]
        maxerr=max(maxerr,abs(lhs-rhs))
print('G covariance max error with phi(sigma^-1):',maxerr)
