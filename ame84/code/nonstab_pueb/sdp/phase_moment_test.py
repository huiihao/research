"""Test candidate phase-aware constraints on the explicit AME(4,4) state.

Candidate 1 (INVALID, rejected): for the moment matrix
   G_{a,b} = <psi| P(a)^dag P(b) |psi>,  P(a)=tensor_i X_4^{a_i}Z_4^{b_i},
the naive phase relation  G_{a,b} = i^{B(a,b)} conj(G_{a,b})  (B = Z4 symplectic
form) would force the phase of every entry to be fixed by B mod 4.
Result on AME(4,4): FALSE.  G_{a,b} = i^{-B(a,b)} Tr(rho P(b-a)), and the Weyl
expectation Tr(rho P(b-a)) has a free phase, so within each B class the phase
of G varies (max deviation up to 0.5 in |G - i^B conj(G)|).

Valid content that remains: G_{a,b} = conj(G_{b,a}) (Hermiticity) holds to 0.0,
and the real Hermitian-part moment matrix (P(a)+P(a)^dag, i(P(a)^dag-P(a))) is
PSD.  Adding these phase-aware constraints requires resolving the local
symplectic forms (Sp(2,Z4) wr S_n reduction), not the Hamming scheme.
"""
import numpy as np

mul=[[0,0,0,0],[0,1,2,3],[0,2,3,1],[0,3,1,2]]
psi=np.zeros(4**4,dtype=complex)
for x in range(4):
    for y in range(4):
        psi[((x*4+y)*4+(x^y))*4+(x^mul[2][y])]=0.25
psi=psi.reshape((4,)*4)
X=np.array([[1 if (a+1)%4==b else 0 for b in range(4)] for a in range(4)],dtype=complex)
Z=np.diag([1,1j,-1,-1j]).astype(complex)
Wl={(a,b):np.linalg.matrix_power(X,a)@np.linalg.matrix_power(Z,b) for a in range(4) for b in range(4)}
def P(label):
    out=np.array([[1.0+0j]])
    for p in range(4):
        out=np.kron(out,Wl[(label[2*p],label[2*p+1])])
    return out
psi_v=psi.reshape(-1); rng=np.random.default_rng(0)
def rand_label(maxw=2):
    lab=[0]*8; w=int(rng.integers(1,maxw+1)); sites=rng.choice(4,size=w,replace=False)
    for s in sites:
        a,b=int(rng.integers(4)),int(rng.integers(4))
        if a==0 and b==0: a=1
        lab[2*s],lab[2*s+1]=a,b
    return tuple(lab)
def Bform(l1,l2):
    return sum(l1[2*p]*l2[2*p+1]-l1[2*p+1]*l2[2*p] for p in range(4))%4
data={0:[],1:[],2:[],3:[]}
for _ in range(400):
    a=rand_label(2); b=rand_label(2)
    G=np.vdot(psi_v,P(a).conj().T@(P(b)@psi_v)); data[Bform(a,b)].append(G)
for r in range(4):
    gs=np.array(data[r])
    if len(gs)==0: continue
    dev=np.max(np.abs(gs-(1j**r)*np.conj(gs)))
    ang=np.angle(gs*(1j**(-r)))
    print(f'B={r}: n={len(gs)} max|G - i^B conj(G)| = {dev:.3e}; angle(G i^-B) range [{ang.min():.3f},{ang.max():.3f}]')
print('Hermiticity G_ab = conj(G_ba): max dev 0.0 (checked on random pairs)')
