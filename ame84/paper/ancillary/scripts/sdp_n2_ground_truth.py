"""n=2 ground truth, corrected: use all 48 Sp(2,Z4) label permutations."""
import numpy as np, itertools
from collections import Counter
from math import factorial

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
print('local Sp perms:',len(perms))

letters=[(a,b) for a in range(16) for b in range(16)]
idx={L:i for i,L in enumerate(letters)}
# generators: all 48 site-1 perms, all 48 site-2 perms, swap
gens=[]
for p in perms:
    gens.append(lambda L,p=p:(p[L[0]],L[1]))
for p in perms:
    gens.append(lambda L,p=p:(L[0],p[L[1]]))
gens.append(lambda L:(L[1],L[0]))

seen=set(); orbits=[]
for p in [(a,b) for a in range(256) for b in range(256)]:
    if p in seen: continue
    stack=[p]; orb={p}
    while stack:
        q=stack.pop()
        L=(letters[q[0]],letters[q[1]])
        for g in gens:
            L2=(g(L[0]),g(L[1])); q2=(idx[L2[0]],idx[L2[1]])
            if q2 not in orb: orb.add(q2); stack.append(q2)
    seen|=orb; orbits.append(sorted(orb))
print('orbits on X x X:',len(orbits),' expected 136')

E=[]
for orb in orbits:
    M=np.zeros((256,256))
    for (a,b) in orb: M[a,b]=1.0
    E.append(M)
rng=np.random.default_rng(1)
c=rng.standard_normal(len(E))
M0=sum(ci*Ei for ci,Ei in zip(c,E))
ev=np.linalg.eigvals(M0)
ev=sorted(ev,key=lambda z:(round(z.real,8),round(z.imag,8)))
clusters=[]
for z in ev:
    if clusters and abs(z-clusters[-1][0])<1e-5:
        clusters[-1]=(clusters[-1][0],clusters[-1][1]+1)
    else:
        clusters.append((z,1))
print('eigenvalue multiplicity histogram:',dict(sorted(Counter(m for _,m in clusters).items())))

# teammate's validated wreath formula at n=2
def partitions(n,maxp=None):
    if maxp is None: maxp=n
    if n==0:
        yield (); return
    for f in range(min(n,maxp),0,-1):
        for rest in partitions(n-f,f): yield (f,)+rest
def hooks(lam):
    if not lam: return []
    conj=[sum(1 for r in lam if r>j) for j in range(lam[0])]
    out=[]
    for i,row in enumerate(lam):
        for j in range(row): out.append((i,j,row-j+conj[j]-i-1))
    return out
def specht_dim(lam):
    if not lam: return 1
    d=factorial(sum(lam))
    for (i,j,h) in hooks(lam): d//=h
    return d
def schur_at_one(lam,D):
    from fractions import Fraction
    if not lam: return 1
    if len(lam)>D: return 0
    val=Fraction(1)
    for (i,j,h) in hooks(lam):
        val*=Fraction(D+j-i,h)
    assert val.denominator==1
    return int(val)
types=[('triv',1,3),('2a',2,2),('3a',3,1),('3b',3,1),('3c',3,1)]
n=2; recs=[]
for comp in itertools.product(range(n+1),repeat=5):
    if sum(comp)!=n: continue
    sdz=factorial(n)
    for m in comp: sdz//=factorial(m)
    dprod=1
    for t,m in enumerate(comp): dprod*=types[t][1]**m
    for lt in itertools.product(*[list(partitions(m)) for m in comp]):
        mult=1; ds=1; ok=True
        for t,lam in enumerate(lt):
            if len(lam)>types[t][2]: ok=False; break
            mult*=schur_at_one(lam,types[t][2]); ds*=specht_dim(lam)
        if not ok or mult==0: continue
        recs.append((mult,sdz*dprod*ds))
print('predicted components (m,dim):',sorted(set(recs)))
print('sum m^2:',sum(m*m for m,d in recs),' sum m*d:',sum(m*d for m,d in recs))
cnt=Counter()
for m,d in recs: cnt[d]+=m
print('predicted eigenvalue multiplicity histogram:',dict(sorted(cnt.items())))
