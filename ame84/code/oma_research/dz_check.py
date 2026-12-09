# -*- coding: utf-8 -*-
"""Check the Dahbi-Zair rank-purity duality on the GF(4) 34/35 seed."""
import numpy as np
from itertools import combinations

rows = ['00101221', '00221110', '12032013', '02301031',
        '11210102', '21001031', '21130300', '10312100']
G = np.array([[int(c) for c in r] for r in rows])
# F4 arithmetic: add = XOR; multiplication table as in the brief
MUL = np.array([[0, 0, 0, 0], [0, 1, 2, 3], [0, 2, 3, 1], [0, 3, 1, 2]])


def rank_f4(A):
    A = A.copy() % 4
    m, n = A.shape
    r = 0
    for c in range(n):
        piv = None
        for i in range(r, m):
            if A[i, c] != 0:
                piv = i
                break
        if piv is None:
            continue
        A[[r, piv]] = A[[piv, r]]
        inv = [1, 1, 3, 2][int(A[r, c])]  # multiplicative inverse in F4
        A[r] = MUL[inv, A[r]]
        for i in range(m):
            if i != r and A[i, c] != 0:
                A[i] = A[i] ^ MUL[A[i, c], A[r]]
        r += 1
    return r


subs = []
for S in combinations(range(8), 4):
    if tuple(sorted(set(range(8)) - set(S))) not in subs:
        subs.append(S)

ranks = []
for S in subs:
    comp = [k for k in range(8) if k not in S]
    B = G[np.ix_(list(S), comp)]
    ranks.append(rank_f4(B))

ranks = np.array(ranks)
print('cross-block ranks:', dict(zip(*np.unique(ranks, return_counts=True))))
for S, r in zip(subs, ranks):
    if r != 4:
        print('non-full cut', S, 'rank', r, 'purity 4^-r =', 4.0 ** (-r))
print('full cuts', int((ranks == 4).sum()), '/', len(subs))
