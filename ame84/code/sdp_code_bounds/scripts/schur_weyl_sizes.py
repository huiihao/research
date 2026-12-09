"""Schur-Weyl reduction sizes for a permutation-invariant/U(4)-invariant
density matrix on (C^4)^{otimes 8} (the direct 65536-dimensional formulation).

(C^4)^{otimes n} = sum_lambda V_lambda (U(4) irrep) tensor W_lambda (S_n irrep).
The commutant of the diagonal U(4) action is C[S_n] (dimension n!).
A U(4)-invariant rho is determined by sum_lambda (dim V_lambda)^2 parameters.
A permutation-invariant rho lives in the commutant of S_n, dimension sum_lambda (dim V_lambda)^2.
A state invariant under both is determined by the number of partitions lambda
(one scalar per U(4) irrep block), i.e. p_{<=4}(n).
"""
from math import comb, factorial

def partitions(n, maxpart=None):
    """All partitions of n with parts nonincreasing and each part <= maxpart."""
    if n == 0:
        yield ()
        return
    if maxpart is None:
        maxpart = n
    for first in range(min(n, maxpart), 0, -1):
        for rest in partitions(n - first, first):
            yield (first,) + rest

def dim_U4(lam):
    # Weyl dimension formula for U(4): prod_{1<=i<j<=4} (lam_i - lam_j + j - i)/(j-i)
    l = list(lam) + [0] * (4 - len(lam))
    num = 1
    den = 1
    for i in range(4):
        for j in range(i + 1, 4):
            num *= (l[i] - l[j] + (j - i))
            den *= (j - i)
    assert num % den == 0
    return num // den

def dim_S8(lam):
    # hook-length formula
    n = sum(lam)
    conj = [sum(1 for x in lam if x >= c) for c in range(1, lam[0] + 1)]
    prod = 1
    for i, row in enumerate(lam):
        for j in range(row):
            hook = (row - j - 1) + (conj[j] - i - 1) + 1
            prod *= hook
    return factorial(n) // prod

n = 8
parts = [p for p in partitions(n) if len(p) <= 4]
print("partitions of 8 with at most 4 parts:", len(parts))
tot = 0
comm = 0
for lam in parts:
    dv = dim_U4(lam)
    dw = dim_S8(lam)
    tot += dv * dw
    comm += dv * dv
    print(lam, "dim U(4)=", dv, "dim S_8=", dw, "product=", dv * dw)
print("check sum dimV*dimW = 4^8:", tot, tot == 4 ** 8)
print("dimension of commutant of S_8 (sum dimV^2):", comm)
print("n! =", factorial(8))
