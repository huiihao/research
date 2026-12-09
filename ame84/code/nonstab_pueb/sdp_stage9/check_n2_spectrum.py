"""n=2 ground truth for the block decomposition.

Group G = Sp(2,Z4) wr S2 on X = [16]^2 (256 letters, dim V=256).
A = Comm_G(V) has dimension 136.  For a generic M0 in A, the eigenvalue
multiplicities on V are m_rho * dim_rho (one cluster of multiplicity dim_rho
for each of the m_rho eigenvalues inside the M_{m_rho} block).

Prediction from A = Sym^2(M_3 + M_2 + C^3):
  components (m_rho, dim_rho); collect m_rho copies of dim_rho.
We compare with the numerical diagonalisation of M0 built from the 136
orbital sums of G on X x X.
"""
import numpy as np, itertools
from itertools import combinations
from collections import Counter

# ---- Sp(2,Z4) permutations on the 16 labels ----
X4=np.array([[1 if (a+1)%4==b else 0 for b in range(4)] for a in range(4)],dtype=complex)
Z4=np.diag([1,1j,-1,-1j]).astype(complex)
labels=[(a,b) for a in range(4) for b in range(4)]
Pm={(a,b):np.linalg.matrix_power(X4,a)@np.linalg.matrix_power(Z4,b) for a,b in labels}
def monomial(U):
    perm=np.zeros(16,dtype=int)
    for ia,lab in enumerate(labels):
        C=U@Pm[lab]@U.conj().T; best=None
        for ib,lab2 in enumerate(labels):
            cc=np.trace(Pm[lab2].conj().T@C)/4
            d=np.linalg.norm(C-cc*Pm[lab2])
            if best is None or d<best[0]: best=(d,ib)
        perm[ia]=best[1]
    return perm
F=np.array([[1j**(a*b) for b in range(4)] for a in range(4)],dtype=complex)/2
gens_sp=[monomial(U) for U in (F,Z4,X4)]

# ---- generators of G on letters (l1,l2), li in [16] ----
def gen_site1(p):
    return lambda L: (p[L[0]],L[1])
def gen_site2(p):
    return lambda L: (L[0],p[L[1]])
def gen_swap(L): return (L[1],L[0])
gens=[gen_site1(p) for p in gens_sp]+[gen_site2(p) for p in gens_sp]+[gen_swap]
letters=[(a,b) for a in range(16) for b in range(16)]
idx={L:i for i,L in enumerate(letters)}

# ---- orbits of G on X x X ----
pair_ids=[(a,b) for a in range(256) for b in range(256)]
seen=set(); orbits=[]
for p in pair_ids:
    if p in seen: continue
    stack=[p]; orb=set([p])
    while stack:
        q=stack.pop()
        L=(letters[q[0]],letters[q[1]])
        for g in gens:
            L2=(g(L[0]),g(L[1]))
            q2=(idx[L2[0]],idx[L2[1]])
            if q2 not in orb:
                orb.add(q2); stack.append(q2)
    seen|=orb; orbits.append(sorted(orb))
print('orbits on X x X:',len(orbits),' expected 136')
print('orbit size sum:',sum(len(o) for o in orbits))
E=[]
for orb in orbits:
    M=np.zeros((256,256))
    for (a,b) in orb: M[a,b]=1.0
    E.append(M)

rng=np.random.default_rng(0)
c=rng.standard_normal(len(E))
M0=sum(ci*Ei for ci,Ei in zip(c,E))
ev=np.linalg.eigvals(M0)
ev=np.round(ev.real,6)+1j*np.round(ev.imag,6)
ev=sorted(ev,key=lambda z:(z.real,z.imag))
# cluster eigenvalues
clusters=[]
for z in ev:
    if clusters and abs(z-clusters[-1][0])<1e-5:
        clusters[-1]=(clusters[-1][0],clusters[-1][1]+1)
    else:
        clusters.append((z,1))
mults=Counter(m for _,m in clusters)
print('eigenvalue multiplicity histogram (multiplicity: count):',dict(sorted(mults.items())))
print('sum of multiplicities:',sum(m for _,m in clusters))

# ---- wreath formula prediction for n=2 ----
def partitions(n,maxp=None):
    if maxp is None: maxp=n
    if n==0:
        yield (); return
    for f in range(min(n,maxp),0,-1):
        for rest in partitions(n-f,f): yield (f,)+rest
def specht_dim(lam):
    from math import factorial
    if not lam: return 1
    conj=[sum(1 for r in lam if r>j) for j in range(lam[0])]
    d=factorial(sum(lam))
    for i,row in enumerate(lam):
        for j in range(row): d//=(row-j+conj[j]-i-1)
    return d
def schur_one(lam,D):
    if not lam: return 1
    if len(lam)>D: return 0
    val=1
    for i,row in enumerate(lam):
        for j in range(row):
            h=row-j+sum(1 for r in lam if r>j)-i-1
            val=val*(D+j-i)//h
    return val
types=[('triv',1,3),('2a',2,2),('3a',3,1),('3b',3,1),('3c',3,1)]
from math import factorial
pred_multiplicities=[]
pred_components=[]
for comp in itertools.product(range(3),repeat=5):
    if sum(comp)!=2: continue
    for lt in itertools.product(*[list(partitions(m)) for m in comp]):
        m=1; dd=1
        ok=True
        for t,lam in enumerate(lt):
            if len(lam)>types[t][2]: ok=False; break
            m*=schur_one(lam,types[t][2])
            dd*=specht_dim(lam)
        if not ok or m==0: continue
        sdz=factorial(2)
        for mm in comp: sdz//=factorial(mm)
        dprod=1
        for t,mm in enumerate(comp): dprod*=types[t][1]**mm
        dim=sdz*dprod*dd
        pred_components.append((m,dim,comp,lt))
        pred_multiplicities += [dim]*m
print('predicted components (m,dim):',sorted((m,d) for m,d,_,_ in pred_components))
print('predicted sum m^2:',sum(m*m for m,_,_,_ in pred_components))
print('predicted eigenvalue multiplicity histogram:',dict(sorted(Counter(pred_multiplicities).items())))
