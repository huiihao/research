"""Block decomposition of the ordinary wreath product Sp(2,Z4) wr S7
acting on the permutation module C^{[16]^7}.

Local Sp(2,Z4) module (stage 5):
    C^16 = 3*triv + 2*2a + 3a + 3b + 3c
i.e. local irrep types alpha with (dim d_alpha, multiplicity n_alpha):
    triv (1,3), 2a (2,2), 3a (3,1), 3b (3,1), 3c (3,1).

Wreath-product irreps are labelled by
  - multiplicities m_alpha >= 0 with sum_alpha m_alpha = 7,
  - Specht partitions lambda_alpha |- m_alpha.
The multiplicity of such an irrep in the permutation module is
    m_rho = prod_alpha s_{lambda_alpha}(1^{d_alpha * n_alpha})
and its dimension is
    dim rho = (7! / prod m_alpha!) * prod d_alpha^{m_alpha}
              * prod dim Specht(lambda_alpha).

Checks: sum_rho m_rho^2 = 170,544 (number of orbitals / commutant dim);
        sum_rho m_rho * dim rho = 16^7 = 268,435,456.
"""
import itertools, math
from math import factorial, comb

def partitions(n):
    def rec(rem, maxp):
        if rem == 0:
            yield ()
            return
        for f in range(min(rem, maxp), 0, -1):
            for rest in rec(rem - f, f):
                yield (f,) + rest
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
    for (i, j, h) in hooks(lam):
        d //= h
    return d

def schur_at_one(lam, D):
    """s_lam(1^D) via hook-content formula."""
    if not lam:
        return 1
    if len(lam) > D:
        return 0
    val = 1
    for (i, j, h) in hooks(lam):
        num = D + j - i
        if num % h != 0:
            # rational value; keep exact via Fraction-free check
            val = val * num / h
        else:
            val = val * (num // h)
    return int(round(val))

# local types: (name, d, n)
types = [('triv', 1, 3), ('2a', 2, 2), ('3a', 3, 1), ('3b', 3, 1), ('3c', 3, 1)]
D_of = [d * n for (_, d, n) in types]
print('local types (name,d,n,D=d*n):', [(nm, d, n, d * n) for (nm, d, n) in types])

n = 7
parts = {m: partitions(m) for m in range(n + 1)}
# precompute s_lambda(1^D) for each type
# reorganize: sv[t][m][idx]
sv = []
for t, (nm, d, nn) in enumerate(types):
    D = d * nn
    sv.append({m: [schur_at_one(lam, D) for lam in parts[m]] for m in range(n + 1)})

records = []
for comp in itertools.product(range(n + 1), repeat=len(types)):
    if sum(comp) != n:
        continue
    sdz = factorial(n)
    for m in comp:
        sdz //= factorial(m)
    dprod = 1
    for t, m in enumerate(comp):
        dprod *= types[t][1] ** m
    # iterate partition tuples
    for lam_tuple in itertools.product(*[parts[m] for m in comp]):
        mult = 1
        dspecht = 1
        for t, lam in enumerate(lam_tuple):
            mult *= sv[t][comp[t]][parts[comp[t]].index(lam)]
            if mult == 0:
                break
            dspecht *= specht_dim(lam)
        if mult == 0:
            continue
        dim = sdz * dprod * dspecht
        records.append((mult, dim, comp, lam_tuple))

sum_m2 = sum(m * m for m, d, c, l in records)
sum_mdim = sum(m * d for m, d, c, l in records)
print('number of wreath irreps with m_rho>0:', len(records))
print('sum m_rho^2   =', sum_m2, ' expected 170,544')
print('sum m_rho*dim =', sum_mdim, ' expected 16^7 =', 16 ** 7)
print('largest m_rho =', max(m for m, d, c, l in records))
print('smallest m_rho =', min(m for m, d, c, l in records))
# trivial irrep: all triv, lambda=(7)
for m, d, c, l in records:
    if c == (7, 0, 0, 0, 0) and l[0] == (7,):
        print('trivial block m_triv =', m, ' dim =', d)
# distribution of m_rho
from collections import Counter
dist = Counter(m for m, d, c, l in records)
print('distinct m_rho values:', sorted(dist))
print('m_rho distribution (value: number of irreps):')
for v in sorted(dist):
    print('  ', v, ':', dist[v])
# largest blocks and their labels
top = sorted(records, key=lambda r: -r[0])[:10]
print('top-10 blocks (m_rho, dim, local multiplicities, partitions):')
for m, d, c, l in top:
    print('   m=%d dim=%d comp=%s lam=%s' % (m, d, c, l))
# save the full list
import numpy as np
np.save('wreath_blocks.npy', np.array([(m, d) for m, d, c, l in records], dtype=np.int64))
with open('wreath_blocks.txt', 'w') as f:
    f.write('# m_rho dim_rho comp lambda\n')
    for m, d, c, l in records:
        f.write('%d %d %s %s\n' % (m, d, c, l))
print('saved wreath_blocks.npy and wreath_blocks.txt')
