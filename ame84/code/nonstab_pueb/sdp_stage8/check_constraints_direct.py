"""Check C0-C4 on Gamma computed directly (no cocycle formulas), for the
original and Clifford-transformed two-ququart maximally entangled state.

If C1/C2 are permutation-covariant, the transformed state must satisfy them.
This also verifies that the constraint set has the PERMUTATION symmetry, not
the monomial one.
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

letters=list(itertools.product(range(4),repeat=4)); idx={A:i for i,A in enumerate(letters)}
Eops={A:np.kron(Pm[(A[0],A[1])],Pm[(A[2],A[3])]) for A in letters}
psi=np.zeros(16,dtype=complex)
for i in range(4): psi[i*4+i]=0.5

def gamma(state):
    chi={A:np.vdot(state,Eops[A]@state) for A in letters}
    G=np.zeros((256,256),dtype=complex)
    for i,A in enumerate(letters):
        for j,B in enumerate(letters):
            G[i,j]=np.conj(chi[A])*chi[B]*np.vdot(state,Eops[A]@(Eops[B].conj().T@state))
    return G

Dn=4**2; K=1; i0=idx[(0,0,0,0)]
def report(G,tag):
    c0=abs(G[i0,i0]-1)
    c1=max(abs(G[i,i0]-G[i,i]) for i in range(256))
    c2=max(abs(G[i].sum()-(Dn/K)*G[i,i]) for i in range(256))
    c3=abs(np.trace(G)-Dn/K)
    c4=abs(G.sum()-(Dn/K)**2)
    print(f'{tag}: C0={c0:.2e} C1={c1:.2e} C2={c2:.2e} C3={c3:.2e} C4={c4:.2e}')
    return max(c0,c1,c2,c3,c4)

G0=gamma(psi); r0=report(G0,'original   ')
rng=np.random.default_rng(3)
res=[]
for t in range(5):
    U=H[rng.integers(len(H))]
    G1=gamma(np.kron(U,np.eye(4))@psi)
    r1=report(G1,f'transform {t}')
    res.append(r1)
print('max over transformed states:',max(res))
