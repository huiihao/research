"""Compare symmetry-reduction sizes for qubit vs ququart Pauli label sets.

Qubit local Pauli labels: {0,1,2,3} = GF(4) = Z2^2. Local symmetry group
of the multiplication table: GL(2,2) ~ S3 (order 6).

Ququart local Pauli labels: Z4^2 (16 elements). Local Clifford group
(symmetries of the Heisenberg-Weyl multiplication, i.e. matrices preserving
the symplectic form up to sign): Sp(2,Z4) and GL(2,Z4).

We count orbits on single labels and on ordered pairs of labels.  A
permutation-invariant (wreath-product) matrix ansatz needs one variable per
multiset of local pair-orbit labels of length n, i.e. C(n+d-1, d-1) with d the
number of local pair orbits.
"""
import itertools
from math import comb

def matmul(A, B, mod):
    return tuple(tuple(sum(A[i][k]*B[k][j] for k in range(2)) % mod for j in range(2)) for i in range(2))

def det(A, mod):
    return (A[0][0]*A[1][1] - A[0][1]*A[1][0]) % mod

def all_gl2(mod):
    mats = []
    for a,b,c,d in itertools.product(range(mod), repeat=4):
        A = ((a,b),(c,d))
        if det(A, mod) % 2 == 1:   # unit in Z4
            mats.append(A)
    return mats

J = ((0,1),(-1 % 4,0))  # symplectic form matrix over Z4

def is_symplectic(A, mod):
    # A^T J A == J (mod mod)
    AT = tuple(zip(*A))
    AJ = matmul(A, J, mod)
    ATJ = matmul(AT, J, mod)
    ATJA = matmul(ATJ, A, mod)
    Jm = tuple(tuple(x % mod for x in row) for row in J)
    return ATJA == Jm

def act(A, v, mod):
    return ((A[0][0]*v[0] + A[0][1]*v[1]) % mod,
            (A[1][0]*v[0] + A[1][1]*v[1]) % mod)

def orbits(elements, group, action):
    elements = list(elements)
    seen = set()
    orbs = []
    for x in elements:
        if x in seen:
            continue
        orb = set()
        for g in group:
            orb.add(action(g, x))
        seen |= orb
        orbs.append(sorted(orb))
    return orbs

def orbit_of_all_pairs(group, action, elems):
    pairs = [(a,b) for a in elems for b in elems]
    return orbits(pairs, group, lambda g, p: (action(g,p[0]), action(g,p[1])))

mod = 4
gl = all_gl2(mod)
sp = [A for A in gl if is_symplectic(A, mod)]
print(f"|GL(2,Z4)| = {len(gl)}")
print(f"|Sp(2,Z4)| = {len(sp)}")

elems = [(a,b) for a in range(mod) for b in range(mod)]

def act_sp(A, v): return act(A, v, mod)
def act_gl(A, v): return act(A, v, mod)

for name, G in [("GL(2,Z4)", gl), ("Sp(2,Z4)", sp)]:
    so = orbits(elems, G, act_gl if name.startswith("GL") else act_sp)
    po = orbit_of_all_pairs(G, act_gl if name.startswith("GL") else act_sp, elems)
    print(f"{name}: single-label orbits = {len(so)} sizes {[len(o) for o in so]}")
    print(f"{name}: pair orbits = {len(po)}")
    # pair-orbit size distribution
    from collections import Counter
    print(f"   pair orbit size distribution: {sorted(Counter(len(o) for o in po).items())}")
    d = len(po)
    for n in (7, 8):
        print(f"   multisets of {d} pair-orbit types of length n={n}: C({n+d-1},{d-1}) = {comb(n+d-1,d-1):,}")

# Qubit: labels 0..3, group GL(2,2) ~ S3 acting on Z2^2
mod2 = 2
gl2 = [A for A in itertools.product(range(2), repeat=4) for A in [((A[0],A[1]),(A[2],A[3]))] if det(A,2)==1]
elems2 = [(a,b) for a in range(2) for b in range(2)]
def act2(A,v): return act(A,v,2)
so2 = orbits(elems2, gl2, act2)
po2 = orbit_of_all_pairs(gl2, act2, elems2)
print(f"\nGL(2,2)~S3: |G|={len(gl2)}, single orbits={len(so2)} sizes {[len(o) for o in so2]}, pair orbits={len(po2)}")
from collections import Counter
print(f"   pair orbit size distribution: {sorted(Counter(len(o) for o in po2).items())}")
for n in (7,):
    d = len(po2)
    print(f"   multisets of {d} pair-orbit types length n={n}: C({n+d-1},{d-1}) = {comb(n+d-1,d-1):,}")

# Number of Terwilliger variables (i,j,t,p) in II(q,n), q=alphabet size
def II_count(q, n):
    c = 0
    for i in range(n+1):
        for j in range(n+1):
            for t in range(min(i,j)+1):
                for p in range(t+1):
                    if i+j <= t+n:
                        c += 1
    return c
print(f"\n|II(4,7)| Terwilliger variables (qubit code, alphabet 4) = {II_count(4,7)}")
print(f"|II(16,8)| Terwilliger variables (qudit code, alphabet 16) = {II_count(16,8)}")
