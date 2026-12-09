"""Verify S_2 = 2 U^perp for maximal isotropic subgroups S <= Z4^{2n}, n=1,2.

Z4^{2n} labels (a,b) per party; symplectic form B((a,b),(a',b')) = sum(a.b'-b.a') mod 4.
T = {0,2}^{2n}; pi = mod-2 reduction to F2^{2n}; U = pi(S); S_2 = S cap T.
Claim: S_2 = 2 U^perp, where U^perp = {w in F2^{2n}: B_2(u,w)=0 for all u in U}.
"""
import itertools, random
import numpy as np

def B(p, q):
    p = np.array(p); q = np.array(q); n = len(p)//2
    return int(p[:n] @ q[n:] - p[n:] @ q[:n]) % 4

def B2(p, q):
    return B(p, q) % 2

def subgroup(gens, mod=4):
    n = len(gens[0])
    out = set()
    for coeff in itertools.product(range(mod), repeat=len(gens)):
        v = np.zeros(n, dtype=int)
        for c, g in zip(coeff, gens):
            v = (v + c*np.array(g)) % mod
        out.add(tuple(v))
    return out

def U_perp(U, dim):
    # U list of F2 vectors of length 2n; return all w with B2(u,w)=0 for all u
    out = []
    for w in itertools.product(range(2), repeat=dim):
        if all(B2(u, w) == 0 for u in U):
            out.append(w)
    return set(out)

def check(gens, n):
    S = subgroup(gens)
    dim = 2*n
    # verify maximal abelian (size 4^n) and isotropic
    assert len(S) == 4**n, (len(S), 4**n)
    assert all(B(p, q) == 0 for p in S for q in S)
    U = set(tuple(x % 2 for x in s) for s in S)
    S2 = set(s for s in S if all(x % 2 == 0 for x in s))  # S cap T
    Uperp = U_perp(U, dim)
    twoU = set(tuple((2*x) % 4 for x in w) for w in Uperp)
    return S2 == twoU, len(U), len(S2), len(twoU)

if __name__ == '__main__':
    # n=1: all isotropic subgroups of order 4 in Z4^2
    n = 1
    elems = [v for v in itertools.product(range(4), repeat=2)]
    order4 = [v for v in elems if any(x % 2 == 1 for x in v)]  # order 4 elements
    ok = 0; tested = 0
    for g in order4:
        if B(g, g) == 0:  # cyclic order 4 groups are isotropic (B(g,g)=0 always)
            S = subgroup([g]); tested += 1
            res = check([g], n)
            ok += res[0]
    # add the 2-torsion subgroup {0,2}^2
    S2 = [(0,0),(0,2),(2,0),(2,2)]
    # represent as generators (0,2),(2,0)
    res = check([(0,2),(2,0)], n)
    tested += 1; ok += res[0]
    print(f"n=1: maximal isotropic subgroups tested {tested}, normal form holds {ok}")
    # n=2 random maximal isotropic subgroups of order 16
    n = 2; dim = 4
    rng = random.Random(1)
    tested = 0; ok = 0
    def rand_iso_group():
        # build by random generators, check closure/isotropy/size
        gens = []
        for _ in range(4):
            for _try in range(2000):
                g = tuple(rng.randrange(4) for _ in range(dim))
                trial = gens + [g]
                S = subgroup(trial)
                if len(S) <= 16 and all(B(p,q)==0 for p in S for q in S):
                    gens = trial
                    break
        return gens if gens and len(subgroup(gens)) == 16 else None
    for _ in range(200):
        gens = rand_iso_group()
        if gens is None: continue
        tested += 1
        res = check(gens, n); ok += res[0]
    print(f"n=2: random maximal isotropic subgroups tested {tested}, normal form holds {ok}")
