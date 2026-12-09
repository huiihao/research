"""Diagnose the 'spot invariance 5.657' line of stage8_n2_idempotents.py.

Correct invariance is conjugation: (U(x)V) E_c (U(x)V)^dag = E_c.
Verify: (a) O_r commute with every monomial generator exactly,
(b) conjugation invariance of every E_c under all 64^2 group pairs,
(c) the commutator U O_r - O_r U is zero (why the original check fired).
"""
import numpy as np, itertools

def build_H():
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
    mons=[monomial(U) for U in (F,Z4,X4)]
    def keym(M): return tuple((round(z.real,8),round(z.imag,8)) for z in M.ravel())
    group={keym(np.eye(16,dtype=complex)):(np.eye(16,dtype=complex),np.arange(16),np.ones(16,dtype=complex))}
    frontier=[(np.eye(16,dtype=complex),np.arange(16),np.ones(16,dtype=complex))]
    while frontier:
        new=[]
        for A,pa,pha in frontier:
            for B,pb,phb in mons:
                C=A@B
                k=keym(C)
                if k not in group:
                    pc=np.empty(16,dtype=int); phc=np.empty(16,dtype=complex)
                    for i in range(16): pc[i]=pa[pb[i]]; phc[i]=pha[pb[i]]*phb[i]
                    group[k]=(C,pc,phc); new.append((C,pc,phc))
        frontier=new
    return [g[0] for g in group.values()],[g[1] for g in group.values()],[g[2] for g in group.values()]

Gs,perms,phases=build_H(); n=len(Gs)
print('|H~| =',n)
# closure check: every perm is a bijection and the perms form a group (spot)
print('all perms bijections:',all(sorted(p.tolist())==list(range(16)) for p in perms))
# orbits
seen=set(); orbits=[]
for a in range(16):
    if a in seen: continue
    o=frozenset(int(p[a]) for p in perms); seen|=set(o); orbits.append(sorted(o))
orbits.sort(key=len)
print('orbit sizes:',[len(o) for o in orbits])
O=[np.diag([1.0 if a in o else 0.0 for a in range(16)]).astype(complex) for o in orbits]

# (a) exact commutation / conjugation invariance of O_r with all group elements
c1=max(np.linalg.norm(U@o-o@U) for U in Gs for o in O)
c2=max(np.linalg.norm(U@o@U.conj().T-o) for U in Gs for o in O)
print('max ||U O_r - O_r U||:',c1)
print('max ||U O_r U^dag - O_r||:',c2)

# (b) conjugation invariance of E_c under all 64^2 group pairs
E=[np.kron(O[c1],O[c2]) for c1,c2 in itertools.product(range(6),repeat=2)]
inv=0.0
for i in range(n):
    for j in range(n):
        K=np.kron(Gs[i],Gs[j])
        for c in E:
            inv=max(inv,np.linalg.norm(K@c@K.conj().T-c))
print('max conjugation deviation over all 4096 pairs x 36 colorings:',inv)

# (c) what the original line measured: coproduct commutator
rng=np.random.default_rng(0)
bad=0.0; which=None
for trial in range(50):
    U=Gs[rng.integers(n)]; V=Gs[rng.integers(n)]
    K=np.kron(U,V)
    for idx,c in enumerate(E):
        v=np.linalg.norm(K@c-c@K)
        if v>bad: bad=v; which=(trial,idx)
print('original-style commutator max:',bad,'at',which)

# (d) S2-orbit sums: idempotents, commute, rank 21
cols=list(itertools.product(range(6),repeat=2))
E=np.array(E)
orb2={}
for c in cols:
    key=frozenset([c,(c[1],c[0])]); orb2.setdefault(key,[]).append(c)
coi={c:i for i,c in enumerate(cols)}
EO=[sum(E[coi[c]] for c in cs) for cs in orb2.values()]
print('#S2 orbits:',len(EO))
print('idempotent deviation:',max(np.linalg.norm(EO[i]@EO[j]-(EO[i] if i==j else 0)) for i in range(21) for j in range(21)))
print('commutator max:',max(np.linalg.norm(EO[i]@EO[j]-EO[j]@EO[i]) for i in range(21) for j in range(21)))
print('rank:',np.linalg.matrix_rank(np.array([e.ravel() for e in EO])))

# (e) is the flip P=S in Comm(G)? (would refute commutativity)
S=np.zeros((256,256),dtype=complex)
for a in range(16):
    for b in range(16): S[a*16+b,b*16+a]=1
print('S commutes with all group pairs:',max(np.linalg.norm(S@np.kron(Gs[i],Gs[j])-np.kron(Gs[i],Gs[j])@S) for i in range(n) for j in range(n)))
# S vs the 21 orbit sums: is S in their span?
import numpy.linalg as la
A=np.array([e.ravel() for e in EO]).T
x,res,rank,sv=la.lstsq(A,S.ravel(),rcond=None)
print('distance(S, span E_O):',np.linalg.norm(A@x-S.ravel()),' rank',rank)
# adjoint twist S*: S^dag = S
