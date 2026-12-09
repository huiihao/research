"""
Brute-force validation of the commutant marginal formula:
for Gamma = sum_S c_|S| F_S on H(x)H, the marginal on (T1 copy A, T2 copy B)
equals sum_U C(a,b,i,|U|) B_U, where B_U = (x)_{p in U} F_p (x) I.
"""
import numpy as np
from itertools import combinations, product
from math import comb


def perm_F_S(n, S):
    """permutation of 2n factor positions for F_S (factor order A0..A(n-1),B0..B(n-1))"""
    perm = list(range(2 * n))
    for p in S:
        perm[p] = n + p
        perm[n + p] = p
    return perm


def delta_perm(x, perm, y):
    # P[x,y] = 1 iff x = perm applied to y (perm maps position->position)
    return all(x[j] == y[perm[j]] for j in range(len(x)))


def marginal_of_perm(n, d, S, T1, T2):
    """partial trace over traced parties of permutation op P_S; returns matrix on kept positions"""
    perm = perm_F_S(n, S)
    kept = list(T1) + [n + t for t in T2]
    traced = [j for j in range(2 * n) if j not in kept]
    k = len(kept)
    configs_k = list(product(range(d), repeat=k))
    configs_t = list(product(range(d), repeat=len(traced)))
    idx = {c: i for i, c in enumerate(configs_k)}
    M = np.zeros((d**k, d**k))
    for r in configs_k:
        for s in configs_k:
            cnt = 0
            for t in configs_t:
                x = [0] * (2 * n)
                y = [0] * (2 * n)
                for pos, j in enumerate(kept):
                    x[j] = r[pos]; y[j] = s[pos]
                for pos, j in enumerate(traced):
                    x[j] = t[pos]; y[j] = t[pos]
                if delta_perm(x, perm, y):
                    cnt += 1
            M[idx[r], idx[s]] = cnt
    return M


def F_factor(d):
    F = np.zeros((d * d, d * d))
    for a in range(d):
        for b in range(d):
            F[a * d + b, b * d + a] = 1
    return F


def B_U_matrix(n, d, T1, T2, U):
    """B_U = product over p in U of the swap of the A_p and B_p coordinates, on the kept space.
    Kept positions are ordered as list(T1)+[n+t for t in T2]."""
    kept = list(T1) + [n + t for t in T2]
    k = len(kept)
    pos = {j: i for i, j in enumerate(kept)}
    # sigma on kept coordinates
    sig = list(range(k))
    for p in U:
        a, b = pos[p], pos[n + p]
        sig[a], sig[b] = b, a
    configs = list(product(range(d), repeat=k))
    idx = {c: i for i, c in enumerate(configs)}
    M = np.zeros((d**k, d**k))
    for s in configs:
        r = tuple(s[sig[i]] for i in range(k))
        M[idx[r], idx[s]] = 1.0
    return M


def check(n, d, seed=0):
    rng = np.random.default_rng(seed)
    K = n // 2
    ck = rng.normal(size=n + 1)
    subsets = [set(S) for k in range(n + 1) for S in combinations(range(n), k)]
    worst = 0.0
    for a in range(K + 1):
        for b in range(K + 1):
            for T1 in combinations(range(n), a):
                for T2 in combinations(range(n), b):
                    i = len(set(T1) & set(T2)); r = n - a - b + i
                    M = sum(ck[len(S)] * marginal_of_perm(n, d, S, T1, T2) for S in subsets)
                    Mf = np.zeros_like(M)
                    I = set(T1) & set(T2)
                    for j in range(0, i + 1):
                        CU = d**(a + b - 2 * i + 2 * r) * sum(
                            ck[j + m1 + m2 + m4] * comb(a - i, m1) * comb(b - i, m2) * comb(r, m4) * d**(-(m1 + m2 + m4))
                            for m1 in range(a - i + 1) for m2 in range(b - i + 1) for m4 in range(r + 1))
                        for U in combinations(sorted(I), j):
                            Mf += CU * B_U_matrix(n, d, T1, T2, set(U))
                    err = np.abs(M - Mf).max()
                    worst = max(worst, err)
    print(f"n={n} d={d}: max |M_brute - M_formula| = {worst:.3e}")


if __name__ == "__main__":
    for (n, d) in [(2, 2), (2, 3), (3, 2), (3, 3), (4, 2)]:
        check(n, d, seed=n * d)
