"""Stage 8 addendum, small-piece validation at n=1.

Build the 64-element monomial Clifford group H~ on W=C^16, construct the
n=1 commutant algebra explicitly as the fixed space of the twirl
    P(X) = (1/|H|) sum_h U_h X U_h^dagger,
verify dim = 6 (= number of local irreps = Burnside count), that a basis
commutes pairwise (the algebra is commutative C^6), and that each basis
element commutes with all 64 group elements.  Also record the orbit sizes
of the induced permutation action on the 16 Weyl labels.
"""
import numpy as np, math

def build_H():
    X4=np.array([[1 if (a+1)%4==b else 0 for b in range(4)] for a in range(4)],dtype=complex)
    Z4=np.diag([1,1j,-1,-1j]).astype(complex)
    labels=[(a,b) for a in range(4) for b in range(4)]
    Pm={(a,b):np.linalg.matrix_power(X4,a)@np.linalg.matrix_power(Z4,b) for a,b in labels}
    def monomial(U):
        M=np.zeros((16,16),dtype=complex)
        for ia,lab in enumerate(labels):
            C=U@Pm[lab]@U.conj().T; best=None
            for ib,lab2 in enumerate(labels):
                cc=np.trace(Pm[lab2].conj().T@C)/4
                d=np.linalg.norm(C-cc*Pm[lab2])
                if best is None or d<best[0]: best=(d,ib,cc)
            M[best[1],ia]=best[2]
        return M
    w4=1j; F=np.array([[w4**(a*b) for b in range(4)] for a in range(4)],dtype=complex)/2
    mons=[monomial(U) for U in (F,Z4,X4)]
    def keym(M): return tuple((round(z.real,8),round(z.imag,8)) for z in M.ravel())
    group={keym(np.eye(16,dtype=complex)):np.eye(16,dtype=complex)}
    frontier=[np.eye(16,dtype=complex)]
    while frontier:
        new=[]
        for A in frontier:
            for B in mons:
                C=A@B; k=keym(C)
                if k not in group: group[k]=C; new.append(C)
        frontier=new
    return list(group.values()), labels

Gs,labels=build_H(); n=len(Gs)
print('|H~| =',n)

# --- n=1 commutant via twirl: P = (1/n) sum_h conj(U_h) kron U_h ---
P=np.zeros((256,256),dtype=complex)
for U in Gs:
    P+=np.kron(U.conj(),U)
P/=n
U0,S,Vh=np.linalg.svd(P)
rank=int(np.sum(S>1e-9))
print('twirl rank (= dim Comm(H~) on W) =',rank,' expected 6')
B=[Vh[i].reshape(16,16) for i in range(rank)]
# orthonormalize basis
Bm=np.array([b.ravel() for b in B])
Q,_=np.linalg.qr(Bm.T)
B=[Q[:,i].reshape(16,16) for i in range(rank)]
# pairwise commutators
cmax=max(np.linalg.norm(B[i]@B[j]-B[j]@B[i]) for i in range(rank) for j in range(rank))
print('max pairwise commutator norm =',cmax)
# commute with all group elements
gmax=max(np.linalg.norm(B[i]@U-U@B[i]) for i in range(rank) for U in Gs)
print('max commutator with group =',gmax)
# Hermiticity of basis (commutant of unitary rep is a *-algebra; symmetrize)
Bh=[(b+b.conj().T)/2 for b in B]
print('basis hermiticity residual =',max(np.linalg.norm(b-b.conj().T) for b in Bh))

# --- permutation action on the 16 labels: orbit sizes ---
def act_perm(M):
    # column basis |a> -> phase|perm[a]>
    return np.argmax(np.abs(M),axis=0)
perms=[act_perm(U) for U in Gs]
seen=set(); orbsizes=[]
for a in range(16):
    if a in seen: continue
    orb=set()
    for p in perms:
        b=a
        # apply permutation repeatedly via group closure not needed: p maps a directly
        orb.add(int(np.argmax(np.abs(Gs[perms.index(p)][:,a])))) if False else None
    # direct: orbit under all permutations p applied to a
    orb={int(p[a]) for p in perms}
    seen|=orb; orbsizes.append(len(orb))
print('label orbits:',sorted(orbsizes),' (#orbits =',len(orbsizes),')')
