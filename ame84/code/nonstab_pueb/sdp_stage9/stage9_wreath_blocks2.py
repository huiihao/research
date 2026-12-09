"""Corrected block decomposition of Sp(2,Z4) wr S7 on C^{[16]^7}.

Commutant algebra: A = Comm(Sp wr S7) = (C^{tensor 7})^{S7} with
    C = Comm_Sp(C^16) = M_3 + M_2 + C + C + C   (dim 16).
Local component matrix sizes n_alpha: triv 3, 2a 2, 3a 3b 3c 1.
For an assignment of local components with multiplicities m_alpha and
Specht partitions lambda_alpha |- m_alpha, the simple component of A is
    m_rho = prod_alpha s_{lambda_alpha}(1^{n_alpha}),
and the G-irrep dimension is
    dim rho = (7!/prod m_alpha!) * prod d_alpha^{m_alpha} * prod dim Specht(lambda_alpha).
Checks: sum m_rho^2 = 170,544;  sum m_rho*dim rho = 16^7.
"""
import itertools
from math import factorial
import numpy as np

def partitions(n):
    def rec(rem, maxp):
        if rem == 0:
            yield (); return
        for f in range(min(rem, maxp), 0, -1):
            for rest in rec(rem - f, f): yield (f,) + rest
    return list(rec(n, n)) if n > 0 else [()]

def hooks(lam):
    if not lam: return []
    conj = [sum(1 for r in lam if r > j) for j in range(lam[0])]
    out = []
    for i, row in enumerate(lam):
        for j in range(row):
            out.append((i, j, row - j + conj[j] - i - 1))
    return out

def specht_dim(lam):
    if not lam: return 1
    d = factorial(sum(lam))
    for (i, j, h) in hooks(lam): d //= h
    return d

def schur_at_one(lam, D):
    if not lam: return 1
    if len(lam) > D: return 0
    val = 1
    for (i, j, h) in hooks(lam):
        num = D + j - i
        if num % h == 0: val *= num // h
        else:
            # exact rational should not occur for hook-content at positive integer D
            from fractions import Fraction
            val = val * Fraction(num, h)
    return int(val)

# local types: name, irrep dimension d, multiplicity in C^16 (commutant matrix size n)
types = [('triv', 1, 3), ('2a', 2, 2), ('3a', 3, 1), ('3b', 3, 1), ('3c', 3, 1)]
n = 7
parts = {m: partitions(m) for m in range(n + 1)}
sv = []
for (nm, d, nn) in types:
    sv.append({m: [schur_at_one(lam, nn) for lam in parts[m]] for m in range(n + 1)})

records = []
for comp in itertools.product(range(n + 1), repeat=len(types)):
    if sum(comp) != n: continue
    idx_lists = [parts[m] for m in comp]
    sdz = factorial(n)
    for m in comp: sdz //= factorial(m)
    dprod = 1
    for t, m in enumerate(comp): dprod *= types[t][1] ** m
    for lam_tuple in itertools.product(*idx_lists):
        mult = 1; dspecht = 1
        for t, lam in enumerate(lam_tuple):
            mult *= sv[t][comp[t]][parts[comp[t]].index(lam)]
            if mult == 0: break
            dspecht *= specht_dim(lam)
        if mult == 0: continue
        dim = sdz * dprod * dspecht
        records.append((mult, dim, comp, lam_tuple))

sum_m2 = sum(m * m for m, d, c, l in records)
sum_mdim = sum(m * d for m, d, c, l in records)
print('local types (name,d,n):', types)
print('number of irreps with m>0:', len(records))
print('sum m_rho^2   =', sum_m2, ' expected 170,544')
print('sum m_rho*dim =', sum_mdim, ' expected 16^7 =', 16 ** 7)
print('largest m_rho =', max(m for m, d, c, l in records))
print('smallest m_rho =', min(m for m, d, c, l in records))
for m, d, c, l in records:
    if c == (7, 0, 0, 0, 0) and l[0] == (7,):
        print('trivial block m_triv =', m, ' dim =', d)
from collections import Counter
dist = Counter(m for m, d, c, l in records)
print('number of distinct m_rho values:', len(dist))
print('m_rho values with counts:')
for v in sorted(dist): print('   %5d : %d' % (v, dist[v]))
top = sorted(records, key=lambda r: -r[0])[:8]
print('largest blocks:')
for m, d, c, l in top:
    print('   m=%d dim=%d comp=%s lam=%s' % (m, d, c, l))
np.save('wreath_blocks2.npy', np.array([(m, d) for m, d, c, l in records], dtype=np.int64))
with open('wreath_blocks2.txt', 'w') as f:
    f.write('# m_rho dim_rho comp lambda\n')
    for m, d, c, l in records: f.write('%d %d %s %s\n' % (m, d, c, l))
print('saved wreath_blocks2.npy/.txt')
