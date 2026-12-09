"""Verify the explicit self-dual [8,4,5]_16 code found by search.

G = [I | A], A A^T = I (char 2)  =>  G G^T = 0, so the row space is self-dual.
We check: self-duality, size 16^4, minimum weight 5, weight distribution, and
the MacWilliams fixed-point identity
    A_j = 16^{-4} sum_i K_j(i;8,16) A_i
which is exactly the KL constraint of the weight-only symmetry-reduced
relaxation with D^n = 4^8 = 16^4 = |C|.
"""
import numpy as np
from gf16_selfdual_mds import gmul, dot, matmul, transpose

A = [[10, 13, 2, 4],
     [7, 8, 2, 12],
     [6, 15, 13, 5],
     [10, 11, 12, 12]]

def kraw(j, i, n, q):
    from math import comb
    return sum(((-1) ** al) * (q - 1) ** (j - al) * comb(i, al) * comb(n - i, j - al)
               for al in range(j + 1))

# self-duality of G=[I|A]
I4 = [[1 if i == j else 0 for j in range(4)] for i in range(4)]
print("A A^T == I :", matmul(A, transpose(A)) == I4)
G = [[(1 if i == j else 0) for j in range(4)] + A[i] for i in range(4)]
print("G G^T == 0 :", matmul(G, transpose(G)) == [[0] * 4 for _ in range(4)])

# enumerate codewords c G, c in F16^4
wt = [0] * 9
count = 0
for c0 in range(16):
    for c1 in range(16):
        for c2 in range(16):
            for c3 in range(16):
                c = [c0, c1, c2, c3]
                w = 0
                for j in range(8):
                    v = 0
                    for t in range(4):
                        v ^= gmul(c[t], G[t][j])
                    if v:
                        w += 1
                wt[w] += 1
                count += 1
print("number of codewords:", count)
print("weight distribution A_j:", wt)
print("min weight among nonzero:", min(j for j in range(1, 9) if wt[j] > 0))
print("A_0 == 1:", wt[0] == 1)

# MacWilliams fixed point (self-dual code, |C| = 16^4)
ok = True
for j in range(9):
    rhs = sum(kraw(j, i, 8, 16) * wt[i] for i in range(9)) // (16 ** 4)
    num = sum(kraw(j, i, 8, 16) * wt[i] for i in range(9))
    if num % (16 ** 4) != 0 or num // (16 ** 4) != wt[j]:
        ok = False
        print(f"  j={j}: MacWilliams rhs={num/(16**4):.6f} vs A_j={wt[j]}")
print("MacWilliams fixed point (self-dual) holds:", ok)
print("D^n =", 4 ** 8, " |C| =", 16 ** 4, " equal:", 4 ** 8 == 16 ** 4)

# MDS check: A_j for 5<=j<=8 should equal C(8,j)*(q-1)*sum_{i=0}^{j-5} (-1)^i C(j-1,i) q^{j-5-i}
from math import comb
mds = [1, 0, 0, 0, 0]
for j in range(5, 9):
    s = sum(((-1) ** i) * comb(j - 1, i) * 16 ** (j - 5 - i) for i in range(j - 4))
    mds.append(comb(8, j) * 15 * s)
print("expected MDS distribution:", mds)
print("matches MDS:", mds == wt)
