"""Independent check of the two covariance laws and the Gamma constraints.

Two ququarts, |Phi> = (1/2) sum_i |ii> (AME(2,4), K=1).
Letters A=(a1,b1,a2,b2) in Z4^4, E_A = P_{a1,b1} (x) P_{a2,b2}.

Direct matrix construction (no formula conventions):
  G_{AB}     = <E_A^dag E_B>            (state Gram / letter Gram)
  Gamma_{AB} = chi_A^* chi_B <E_A E_B^dag>   with chi_A = <E_A>.

For a local Clifford U on ququart 1, with U P_a U^dag = phi_a P_{S(a)}:
  - G transforms with monomial phases;
  - Gamma transforms as a PURE PERMUTATION (all phases cancel);
  - the Lovasz constraints C0..C4 are permutation-invariant, so they must
    hold for every locally Clifford-transformed state.
"""
import numpy as np, itertools

X4=np.array([[1 if (a+1)%4==b else 0 for b in range(4)] for a in range(4)],dtype=complex)
Z4=np.diag([1,1j,-1,-1j]).astype(complex)
labels=[(a,b) for a in range(4) for b in range(4)]
Pm={(a,b):np.linalg.matrix_power(X4,a)@np.linalg.matrix_power(Z4,b) for a,b in labels}
def keym(M): return tuple(np.round(M.ravel(),8).tolist())
w4=1j; F=np.array([[w4**(a*b) for b in range(4)] for a in range(4)],dtype=complex)/2
gens=[F,Z4,X4]
group={keym(np.eye(4,dtype=complex)):np.eye(4,dtype=complex)}; front=[np.eye(4,dtype=complex)]
while front:
    new=[]
    for A in front:
        for B in gens:
            C=A@B; k=keym(C)
            if k not in group: group[k]=C; new.append(C)
    front=new
H=list(group.values())
print('|H| =',len(H))
# monomial action of each U on the 16 labels
def mono(U):
    perm=np.zeros(16,dtype=int); ph=np.zeros(16,dtype=complex)
    for ia,lab in enumerate(labels):
        C=U@Pm[lab]@U.conj().T; best=None
        for ib,lab2 in enumerate(labels):
            cc=np.trace(Pm[lab2].conj().T@C)/4
            d=np.linalg.norm(C-cc*Pm[lab2])
            if best is None or d<best[0]: best=(d,ib,cc)
        perm[ia]=best[1]; ph[ia]=best[2]
    return perm,ph
# product phase table on single-site labels: Pm[a]Pm[b] = c(a,b) Pm[a+b]
cidx={lab:i for i,lab in enumerate(labels)}
c=np.zeros((16,16),dtype=complex)
for ia,la in enumerate(labels):
    for ib,lb in enumerate(labels):
        Pr=Pm[la]@Pm[lb]
        lc=((la[0]+lb[0])%4,(la[1]+lb[1])%4)
        cc=np.trace(Pm[lc].conj().T@Pr)/4
        assert np.linalg.norm(Pr-cc*Pm[lc])<1e-12
        c[ia,ib]=cc
print('product phase table ok; sample phases',c[0,0],c[1,0],c[0,1],c[1,1])

# global letters
letters=list(itertools.product(range(4),repeat=4))  # (a1,b1,a2,b2)
L=len(letters)
def Eop(A): return np.kron(Pm[(A[0],A[1])],Pm[(A[2],A[3])])
Eops=[Eop(A) for A in letters]
idx={A:i for i,A in enumerate(letters)}
psi=np.zeros(16,dtype=complex)
for i in range(4): psi[i*4+i]=0.5
def moments(state): return np.array([np.vdot(state,E@state) for E in Eops])
chi=moments(psi)
# Gamma from the definition, using the true product phase and chi_{A-B}
def Gamma(chi):
    G=np.zeros((L,L),dtype=complex)
    for i,A in enumerate(letters):
        l1=cidx[(A[0],A[1])]; l2=cidx[(A[2],A[3])]
        for j,B in enumerate(letters):
            m1=cidx[((A[0]-B[0])%4,(A[1]-B[1])%4)]; m2=cidx[((A[2]-B[2])%4,(A[3]-B[3])%4)]
            # E_A E_B^dag = (P_A1 P_-B1) (x) (P_A2 P_-B2)
            b1=cidx[((-B[0])%4,(-B[1])%4)]; b2=cidx[((-B[2])%4,(-B[3])%4)]
            phase=c[l1,b1]*c[l2,b2]
            G[i,j]=np.conj(chi[i])*chi[j]*phase*chi[idx[((A[0]-B[0])%4,(A[1]-B[1])%4,(A[2]-B[2])%4,(A[3]-B[3])%4)]]
    return G
Gam=Gamma(chi)
def report(G,tag):
    Dn=4**2; K=1; i0=idx[(0,0,0,0)]
    c0=abs(G[i0,i0]-1)
    c1=max(abs(G[i,i0]-G[i,i]) for i in range(L))
    c2=max(abs(G[i].sum()-(Dn/K)*G[i,i]) for i in range(L))
    c3=abs(np.trace(G)-Dn/K)
    c4=abs(G.sum()-(Dn/K)**2)
    off=np.max(np.abs(G-np.diag(np.diag(G))))
    print(f'{tag}: C0={c0:.2e} C1={c1:.2e} C2={c2:.2e} C3={c3:.2e} C4={c4:.2e} offdiag={off:.2e}')
    return max(c0,c1,c2,c3,c4)
report(Gam,'original Gamma  ')
# transform: U on ququart 1
rng=np.random.default_rng(3)
U=H[rng.integers(len(H))]
perm,ph=mono(U)
# letter permutation S on the first site, identity on the second
Sarr=np.empty(L,dtype=int)
for i,A in enumerate(letters):
    Sarr[i]=idx[(labels[perm[cidx[(A[0],A[1])]]][0],labels[perm[cidx[(A[0],A[1])]]][1],A[2],A[3])]
Sinv=np.argsort(Sarr)
phi_letter=np.array([ph[cidx[(A[0],A[1])]] for A in letters])
psi2=np.kron(U,np.eye(4))@psi
chi2=moments(psi2)
Gam2=Gamma(chi2)
report(Gam2,'transformed Gamma')
# covariance laws
# Gamma: Gam2_{AB} =? Gam_{Sinv A, Sinv B}
err_pure=0.0; err_phase=0.0
for i in range(L):
    for j in range(L):
        lhs=Gam2[i,j]
        r_pure=Gam[Sinv[i],Sinv[j]]
        err_pure=max(err_pure,abs(lhs-r_pure))
        r_ph=phi_letter[Sinv[i]]*np.conj(phi_letter[Sinv[j]])*Gam[Sinv[i],Sinv[j]]
        err_phase=max(err_phase,abs(lhs-r_ph))
print('Gamma covariance: |Gam2 - pure permutation Gam| max =',err_pure)
print('Gamma covariance: |Gam2 - phase-dressed Gam|    max =',err_phase)
# Gram matrix covariance
def Gram(state):
    v=[E@state for E in Eops]
    return np.array([[np.vdot(v[i],v[j]) for j in range(L)] for i in range(L)])
G0=Gram(psi); G1=Gram(psi2)
errG_phase=0.0; errG_pure=0.0
for i in range(L):
    for j in range(L):
        errG_phase=max(errG_phase,abs(G1[i,j]-phi_letter[Sinv[i]]*np.conj(phi_letter[Sinv[j]])*G0[Sinv[i],Sinv[j]]))
        errG_pure=max(errG_pure,abs(G1[i,j]-G0[Sinv[i],Sinv[j]]))
print('Gram covariance with monomial phases max =',errG_phase,' pure permutation max =',errG_pure)
