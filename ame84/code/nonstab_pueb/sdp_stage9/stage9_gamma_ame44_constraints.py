"""Validate the Gamma constraint set on the corrected AME(4,4) control.

State: |x,y,x+y,x+alpha*y>, alpha*y = mul[2][y] = [0,2,3,1]  (all 2-party
marginals exactly I/16; verified).  Gamma_{AB} = chi_A^* chi_B <E_A E_B^dag>,
letters A in Z4^8 (4 ququarts x 16 Weyl labels).

Fast Pauli transform: f(A) = Tr(rho E_A) computed by contracting the density
tensor with the single-site matrices U[p,y,x] = Pm[p][y,x] (tensordot, no
65k-loop).  The state is a stabilizer state: f is supported on a 256-element
subgroup S, so Gamma is supported on S x S and all constraints are exact.
"""
import numpy as np, itertools, time
X4=np.array([[1 if (a+1)%4==b else 0 for b in range(4)] for a in range(4)],dtype=complex)
Z4=np.diag([1,1j,-1,-1j]).astype(complex)
labels=[(a,b) for a in range(4) for b in range(4)]
idx={l:i for i,l in enumerate(labels)}
Pm={(a,b):np.linalg.matrix_power(X4,a)@np.linalg.matrix_power(Z4,b) for a,b in labels}
U=np.array([Pm[l] for l in labels],dtype=complex)  # U[p,y,x]
mul=[[0,0,0,0],[0,1,2,3],[0,2,3,1],[0,3,1,2]]
psi=np.zeros(256,dtype=complex)
for x in range(4):
    for y in range(4):
        psi[((x*4+y)*4+(x^y))*4+(x*mul[2][y] if False else x^mul[2][y])]=0.25
psi=psi.ravel()
R=np.outer(psi,psi.conj()).reshape((4,)*8)  # [x1,x2,x3,x4,y1,y2,y3,y4]
# apply transform at sites 1..4
F=R
for site in range(4):
    # current axes after k sites: [p_k,...,p_1, x_{k+1}..x4, y_{k+1}..y4]
    # find x,y axes: for site k (0-based), x axis = k (since p axes occupy 0..k-1, x_{k+1} at k)
    # y axis = k + (4-k) = 4? Let's compute: axes: k p's + (4-k) x's + (4-k) y's
    xax=site
    yax=site+(4-site)  # position of y_{site+1}
    F=np.tensordot(U,F,axes=([1,2],[yax,xax]))
    # resulting axes: [p, p_site..p_1, remaining x's, remaining y's]
# F now has axes [p4,p3,p2,p1]; transpose to [p1,p2,p3,p4]
F=np.transpose(F,(3,2,1,0))
fs=F.reshape(4**8)  # index = np.ravel_multi_index(A,(4,)*8)
print('f transform done')
mask=np.abs(fs)>1e-8
S=[A for A in itertools.product(range(4),repeat=8) if mask[np.ravel_multi_index(A,(4,)*8)]]
print('stabilizer support size:',len(S),' (expected 4^4=256)')
vals=np.array([fs[np.ravel_multi_index(A,(4,)*8)] for A in S])
print('|f| on support min/max:',np.abs(vals).min(),np.abs(vals).max())
outside=np.abs(fs[~mask]); print('f outside support max:',outside.max() if outside.size else 0.0)
# phase tables
def prod_phase(l1,l2):
    Pr=Pm[l1]@Pm[l2]; lc=((l1[0]+l2[0])%4,(l1[1]+l2[1])%4)
    return np.trace(Pm[lc].conj().T@Pr)/4
def dag_phase(l):
    neg=((-l[0])%4,(-l[1])%4); return np.trace(Pm[neg].conj().T@Pm[l].conj().T)/4
ph_tab={(a,b,c,d):prod_phase((a,b),(c,d)) for a in range(4) for b in range(4) for c in range(4) for d in range(4)}
dag_tab={l:dag_phase(l) for l in labels}
def sub(A,B): return tuple((A[i]-B[i])%4 for i in range(8))
def full_phase(A,B):
    ph=1.0+0j
    for s in range(4):
        la=(A[2*s],A[2*s+1]); lb=(B[2*s],B[2*s+1])
        nb=((-lb[0])%4,(-lb[1])%4)
        ph*=dag_tab[lb]*ph_tab[(la[0],la[1],nb[0],nb[1])]
    return ph
def wt(A): return sum(1 for s in range(4) if (A[2*s],A[2*s+1])!=(0,0))
idxS={A:i for i,A in enumerate(S)}
nS=len(S)
Gam=np.zeros((nS,nS),dtype=complex)
for i,A in enumerate(S):
    fA=fs[np.ravel_multi_index(A,(4,)*8)]
    for j,B in enumerate(S):
        fB=fs[np.ravel_multi_index(B,(4,)*8)]
        C=sub(A,B)
        fC=fs[np.ravel_multi_index(C,(4,)*8)]
        Gam[i,j]=np.conj(fA)*fB*full_phase(A,B)*fC
zero=(0,)*8; i0=idxS[zero]
Dn=4**4; K=1
c0=abs(Gam[i0,i0]-1)
c1=max(abs(Gam[i,i0]-Gam[i,i]) for i in range(nS))
c2=max(abs(Gam[i].sum()-(Dn/K)*Gam[i,i]) for i in range(nS))
c3=abs(np.trace(Gam)-Dn/K)
c4=abs(Gam.sum()-(Dn/K)**2)
print('C0..C4 residuals:',c0,c1,c2,c3,c4)
print('max |Gamma-Gamma^dag|:',np.max(np.abs(Gam-Gam.conj().T)))
delta=3; bad=0; maxbad=0.0; forbidden=0
for i,A in enumerate(S):
    for j,B in enumerate(S):
        if (0<wt(A)<delta) or (0<wt(B)<delta) or (0<wt(sub(A,B))<delta):
            forbidden+=1
            if abs(Gam[i,j])>1e-10:
                bad+=1; maxbad=max(maxbad,abs(Gam[i,j]))
print('pure zeros on support: forbidden pairs',forbidden,'nonzero',bad,'max',maxbad)
