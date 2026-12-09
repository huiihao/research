"""n=2 closure test of the symmetric reduction.

Take the AME(2,4) state (maximally entangled), build the 256x256 Gamma matrix,
average over G = Sp(2,Z4) wr S2 (all 4608 elements, pure permutations on the
letter indices; phases cancel in Gamma), and check:
  - the average is invariant (constant on G-orbits of letter pairs),
  - it is PSD,
  - it satisfies C0-C4 exactly.
This validates the averaging argument used for the Gamma relaxation.
"""
import numpy as np, itertools

X4=np.array([[1 if (a+1)%4==b else 0 for b in range(4)] for a in range(4)],dtype=complex)
Z4=np.diag([1,1j,-1,-1j]).astype(complex)
labels=[(a,b) for a in range(4) for b in range(4)]
Pm={(a,b):np.linalg.matrix_power(X4,a)@np.linalg.matrix_power(Z4,b) for a,b in labels}

def det(A): return (A[0][0]*A[1][1]-A[0][1]*A[1][0])%4
def mul(A,B): return tuple(tuple(sum(A[i][k]*B[k][j] for k in range(2))%4 for j in range(2)) for i in range(2))
J=((0,1),(3,0))
def is_sp(A):
    AT=tuple(zip(*A)); return mul(mul(AT,J),A)==tuple(tuple(x%4 for x in r) for r in J)
Sp=[A for A in [((a,b),(c,d)) for a,b,c,d in itertools.product(range(4),repeat=4)]
    if det(A)%2==1 and is_sp(A)]
def act(A,v): return ((A[0][0]*v[0]+A[0][1]*v[1])%4,(A[1][0]*v[0]+A[1][1]*v[1])%4)
perms=[[labels.index(act(A,l)) for l in labels] for A in Sp]
print('|Sp|=',len(Sp))

letters=list(itertools.product(range(4),repeat=4))  # two-ququart letters
idx={A:i for i,A in enumerate(letters)}
Eops={A:np.kron(Pm[(A[0],A[1])],Pm[(A[2],A[3])]) for A in letters}
psi=np.zeros(16,dtype=complex)
for i in range(4): psi[i*4+i]=0.5

# Gamma matrix
chi={A:np.vdot(psi,Eops[A]@psi) for A in letters}
Gam=np.zeros((256,256),dtype=complex)
for i,A in enumerate(letters):
    for j,B in enumerate(letters):
        Gam[i,j]=np.conj(chi[A])*chi[B]*np.vdot(psi,Eops[A]@(Eops[B].conj().T@psi))

# group action on letters: (h1,h2) and swap
def acted(A,h1,h2,swap):
    l1=labels[h1[labels.index((A[0],A[1]))]]
    l2=labels[h2[labels.index((A[2],A[3]))]]
    if swap: l1,l2=l2,l1
    return tuple(l1)+tuple(l2)

# average via permutation action: Gam_avg[S(A),S(B)] = Gam_avg[A,B]
# accumulate orbit sums: value on orbit = mean of Gam over orbit
# build orbit id of each pair (A,B)
pair_orbits={}
vals={}
for A in letters:
    for B in letters:
        pass
# efficient: process one A row at a time is still 65536 pairs * 4608 too big.
# Instead: Gam_avg = (1/|G|) sum_{h1,h2,swap} P Gam P^T.
# Apply to matrix: (P Gam P^T)[i,j] = Gam[pinv[i],pinv[j]] where p is the
# permutation i -> S(i).  Sum over the 48*48*2 group elements.
# 4608 * 256*256 ~ 3e8 complex ops; vectorise per element with numpy indexing.
Gsum=np.zeros((256,256),dtype=complex)
count=0
# precompute the permutation arrays for each (h1,h2,swap)
# to save time, exploit that the action is a product: first average over h1
# on the first letter coordinate and h2 on the second, then the swap.
# Do it directly but vectorised.
for swap in (0,1):
    for h1 in perms:
        for h2 in perms:
            # permutation p on letter index: p[A] = index of acted(A)
            # build p as an array once per (h1,h2,swap)
            p=np.empty(256,dtype=int)
            for i,A in enumerate(letters):
                p[i]=idx[acted(A,h1,h2,swap)]
            # (P Gam P^T)[i,j]=Gam[p[i],p[j]]? depends on convention; use
            # invariance: define the action on the pair (A,B) as (p[A],p[B]);
            # the averaged matrix satisfies avg[p[A],p[B]]=avg[A,B], so
            # avg = mean of Gam[p[A],p[B]] over group elements.
            Gsum+=Gam[np.ix_(p,p)]
            count+=1
Gavg=Gsum/count
print('group elements averaged:',count)
print('hermiticity:',np.max(np.abs(Gavg-Gavg.conj().T)))
print('PSD min eigenvalue:',np.linalg.eigvalsh((Gavg+Gavg.conj().T)/2).min())
# invariance check on random pairs
rng=np.random.default_rng(0)
err=0.0
for _ in range(200):
    A=letters[rng.integers(256)]; B=letters[rng.integers(256)]
    h1=perms[rng.integers(48)]; h2=perms[rng.integers(48)]
    A2=acted(A,h1,h2,0); B2=acted(B,h1,h2,0)
    err=max(err,abs(Gavg[idx[A],idx[B]]-Gavg[idx[A2],idx[B2]]))
print('invariance max error (random pairs):',err)
# C0-C4
Dn=16; K=1; i0=idx[(0,0,0,0)]
c0=abs(Gavg[i0,i0]-1)
c1=max(abs(Gavg[i,i0]-Gavg[i,i]) for i in range(256))
c2=max(abs(Gavg[i].sum()-(Dn/K)*Gavg[i,i]) for i in range(256))
c3=abs(np.trace(Gavg)-Dn/K)
c4=abs(Gavg.sum()-(Dn/K)**2)
print('C0..C4:',c0,c1,c2,c3,c4)
