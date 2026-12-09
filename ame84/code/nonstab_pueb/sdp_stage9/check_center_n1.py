"""n=1 center check: A_1 = Comm_Sp(C^16) should have center dimension 5
(simple components M_3, M_2, C, C, C) and block sizes 3,2,1,1,1."""
import numpy as np, itertools

def det(A): return (A[0][0]*A[1][1]-A[0][1]*A[1][0])%4
def mul(A,B): return tuple(tuple(sum(A[i][k]*B[k][j] for k in range(2))%4 for j in range(2)) for i in range(2))
J=((0,1),(3,0))
def is_sp(A):
    AT=tuple(zip(*A)); return mul(mul(AT,J),A)==tuple(tuple(x%4 for x in r) for r in J)
Sp=[A for A in [((a,b),(c,d)) for a,b,c,d in itertools.product(range(4),repeat=4)]
    if det(A)%2==1 and is_sp(A)]
labels=[(a,b) for a in range(4) for b in range(4)]
def act(A,v): return ((A[0][0]*v[0]+A[0][1]*v[1])%4,(A[1][0]*v[0]+A[1][1]*v[1])%4)
perms=[[labels.index(act(A,l)) for l in labels] for A in Sp]
# orbits on pairs
seen=set(); orbits=[]
for a in range(16):
    for b in range(16):
        if (a,b) in seen: continue
        orb=set((p[a],p[b]) for p in perms); seen|=orb; orbits.append(sorted(orb))
print('orbits on pairs:',len(orbits))
E=[]
for orb in orbits:
    M=np.zeros((16,16))
    for (a,b) in orb: M[a,b]=1.0
    E.append(M)
# random element
rng=np.random.default_rng(0)
c=rng.standard_normal(len(E))
M0=sum(ci*Ei for ci,Ei in zip(c,E))
B=[Ei@M0-M0@Ei for Ei in E]
Bf=np.array([b.ravel() for b in B])
K=Bf@Bf.conj().T
# nullity of K = dim centralizer of M0; generic -> center
sv=np.linalg.svd(K,compute_uv=False)
tol=1e-8*sv[0]
nullity=int((sv<tol).sum())
print('singular values:',np.round(sv,6))
print('center dimension (nullity):',nullity,'expected 5')
