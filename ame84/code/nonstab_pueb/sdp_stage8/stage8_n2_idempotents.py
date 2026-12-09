"""Stage 8 addendum, n=2 constructive check of the global commutant.

At n=1 the label orbits O_1..O_6 (sizes 1,1,2,4,4,4) carry the six irreps,
and the orbit sums O_r = sum_{a in orbit r} |a><a| are orthogonal
projections spanning Comm(H~) = C^6.

At n=2, G = H~^2 rtimes S2.  The 36 coloring idempotents
    E_c = O_{c1} (x) O_{c2},   c in [6]^2,
are orthogonal projections in Comm(H~^2); the S2-orbit sums
    E_[c] = sum_{c' in S2-orbit of c} E_{c'}
are orthogonal projections spanning Comm(G).  There are C(7,2)=21 orbits.
We verify: orthogonality, invariance (spot checks incl. swap), dimension 21.
"""
import numpy as np, itertools, math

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
    return list(group.values())

Gs=build_H(); n=len(Gs)
# label orbits
perms=[np.argmax(np.abs(U),axis=0) for U in Gs]
seen=set(); orbits=[]
for a in range(16):
    if a in seen: continue
    o=frozenset(int(p[a]) for p in perms); seen|=set(o); orbits.append(sorted(o))
orbits.sort(key=len)
print('label orbit sizes:',[len(o) for o in orbits])
O=[np.diag([1.0 if a in o else 0.0 for a in range(16)]).astype(complex) for o in orbits]
# checks at n=1
print('sum O_r = I:',np.linalg.norm(sum(O)-np.eye(16)))
print('max ||O_r O_s - d_rs O_r||:',
      max(np.linalg.norm(O[r]@O[s]-(O[r] if r==s else 0)) for r in range(6) for s in range(6)))
# n=2 coloring idempotents
E=[]
cols=list(itertools.product(range(6),repeat=2))
for c in cols:
    E.append(np.kron(O[c[0]],O[c[1]]))
# orthogonality
emax=max(np.linalg.norm(E[i]@E[j]-(E[i] if i==j else 0)) for i in range(36) for j in range(36))
print('E_c orthogonality max deviation:',emax)
# spot invariance under group and swap
rng=np.random.default_rng(0)
S=np.zeros((256,256),dtype=complex)
for a in range(16):
    for b in range(16):
        S[a*16+b,b*16+a]=1
inv=0.0
for _ in range(20):
    U=Gs[rng.integers(n)]; V=Gs[rng.integers(n)]
    for c in E:
        inv=max(inv,np.linalg.norm((np.kron(U,V))@c-c@(np.kron(U,V))),
                np.linalg.norm(S@c@S-c))
print('spot invariance (group and swap) max:',inv)
# S2-orbit sums
orb2={}
for c in cols:
    key=frozenset([c,(c[1],c[0])])
    orb2.setdefault(key,[]).append(c)
EO=[]
for key,cs in orb2.items():
    EO.append(sum(E[cols.index(c)] for c in cs))
print('number of S2-orbits on [6]^2:',len(EO),' expected',math.comb(7,2))
omax=max(np.linalg.norm(EO[i]@EO[j]-(EO[i] if i==j else 0)) for i in range(len(EO)) for j in range(len(EO)))
print('orbit-sum idempotents orthogonality max deviation:',omax)
print('commutator max:',max(np.linalg.norm(EO[i]@EO[j]-EO[j]@EO[i]) for i in range(len(EO)) for j in range(len(EO))))
print('rank of span:',np.linalg.matrix_rank(np.array([e.ravel() for e in EO])))
