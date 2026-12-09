"""Stage 9: explicit PSD block decomposition of the Sp(2,Z4) wr S7 commutant.

Verified local decomposition (stage 5, char_fixed.py):
    C^16 = 3 * 1  +  2 * 2a  +  3a + 3b + 3c        (C^16 under Sp(2,Z4))
so the local commutant is
    A_1 = End_Sp(C^16) = M_3(C) + M_2(C) + C + C + C ,
dim 9+4+3 = 16.  Since C^16 is multiplicity-free apart from these repeated
irreps, the global commutant of Sp(2,Z4) wr S7 on (C^16)^{otimes 7} is

    A = (A_1^{otimes 7})^{S_7} = Sym^7(A_1)
      = sum_{a+b+c=7} Sym^a(M_3) (x) Sym^b(M_2) (x) Sym^c(C^3).

With Sym^a(M_d) = Schur_a(d) = sum_{lambda |- a, ell(lambda)<=d} M_{s_lambda(1^d)},
the PSD blocks are
    size m = s_lambda(1^3) * s_mu(1^2),   lambda|-a, mu|-b,
each with multiplicity C(c+2,2) (multisets of the c remaining sites over 3
colours).  Check: sum m^2 = 170,544, the number of Sp wr S7 orbitals on pairs
of letters (stage 6 phase-free transfer).  Consequence: the moment SDP reduces
to 815 small PSD blocks of size at most 72, not 412.
"""
from math import comb, factorial
import itertools

def partitions(n, maxpart=None):
    if maxpart is None: maxpart = n
    if n == 0:
        yield ()
        return
    for f in range(min(n, maxpart), 0, -1):
        for rest in partitions(n - f, f):
            yield (f,) + rest

def gl_dim(lam, d):
    """dim of GL(d) irrep lambda via the Weyl dimension formula."""
    lam = list(lam) + [0] * (d - len(lam))
    num = 1
    den = 1
    for i in range(d):
        for j in range(i + 1, d):
            num *= (lam[i] - lam[j] + j - i)
            den *= (j - i)
    assert num % den == 0
    return num // den

# sanity: GL dimension formula against known SU(3) dims
assert gl_dim((7,), 3) == 36 and gl_dim((6,1), 3) == 48 and gl_dim((5,2), 3) == 42
assert gl_dim((4,1), 3) == 24 and gl_dim((7,), 2) == 8 and gl_dim((1,), 2) == 2

blocks = []  # (m, multiplicity)
for a in range(0, 8):
    for b in range(0, 8 - a):
        c = 7 - a - b
        ncolor = comb(c + 2, 2)  # multisets of c sites over 3 colours
        for lam in partitions(a):
            if len(lam) > 3: continue
            d3 = gl_dim(lam, 3)
            for mu in partitions(b):
                if len(mu) > 2: continue
                d2 = gl_dim(mu, 2)
                blocks.append((d3 * d2, ncolor))

nfamilies = len(blocks)
nblocks = sum(mult for _, mult in blocks)
sumsq = sum(m * m * mult for m, mult in blocks)
maxm = max(m for m, _ in blocks)
from collections import Counter
hist = Counter()
for m, mult in blocks:
    hist[m] += mult
print('number of (a,b,lambda,mu) families:', nfamilies)
print('number of PSD blocks (with colour multiplicities):', nblocks)
print('sum of squares  :', sumsq, ' expected 170544', sumsq == 170544)
print('max block size  :', maxm)
print('size histogram (size: number of blocks):')
for s in sorted(hist):
    print(f'  {s:4d} : {hist[s]}')
# also the Schur-algebra dimension checks per (a,b)
tot = 0
for a in range(8):
    for b in range(8 - a):
        c = 7 - a - b
        schur3 = sum(gl_dim(l, 3) ** 2 for l in partitions(a) if len(l) <= 3)
        schur2 = sum(gl_dim(m, 2) ** 2 for m in partitions(b) if len(m) <= 2)
        tot += schur3 * schur2 * comb(c + 2, 2)
print('per-(a,b) Schur dimension sum:', tot, tot == 170544)
