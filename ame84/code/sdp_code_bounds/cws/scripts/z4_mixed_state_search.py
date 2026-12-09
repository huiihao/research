"""Random search for a 3-uniform Z4-Weyl stabilizer state on n=7 ququarts.

Needed for a CWS word stabilizer: a maximal abelian subgroup S <= Z4^14,
|S| = 4^7, no -I, with every nonidentity element of weight >= 4.

For composite d=4 the stabilizer group need not be free: its type is
Z4^a x Z2^b with 2a+b=14, a=0..7.  We generate random states of each type by
starting from the product state
  a sites in |0>            (stabilizer Z_i, order 4)
  7-a sites in (|0>+|2>)/sqrt2 (stabilizers X_i^2, Z_i^2, order 2)
and applying random local Clifford (Sp(2,Z4)) gates and random CZ^t gates.
Conjugation preserves the group structure and the weight of each element.

Group elements are enumerated via the a order-4 generators (coefficients mod 4)
and 2(7-a) order-2 generators (coefficients mod 2): 4^7 elements.
"""
import itertools
import numpy as np
import random
import json
import sys

n = 7
Q = 4
J = ((0, 1), (-1 % Q, 0))


def matmul(A, B):
    return tuple(tuple(sum(A[i][k] * B[k][j] for k in range(2)) % Q for j in range(2)) for i in range(2))


def det(A):
    return (A[0][0] * A[1][1] - A[0][1] * A[1][0]) % Q


def sp_matrices():
    out = []
    for a, b, c, d in itertools.product(range(Q), repeat=4):
        A = ((a, b), (c, d))
        if det(A) % 2 == 0:
            continue
        AT = tuple(zip(*A))
        S = matmul(matmul(AT, J), A)
        Jm = tuple(tuple(x % Q for x in row) for row in J)
        if S == Jm:
            out.append(A)
    return out


SP = sp_matrices()


def product_generators(a):
    """Return (generator matrix m x 14, orders list)."""
    gens = []
    orders = []
    for i in range(a):                      # |0> sites, order 4
        g = np.zeros(14, dtype=np.int16)
        g[i] = 1                            # Z_i
        gens.append(g)
        orders.append(4)
    for i in range(a, n):                   # (|0>+|2>)/sqrt2 sites
        g = np.zeros(14, dtype=np.int16)
        g[n + i] = 2                        # X_i^2
        gens.append(g)
        orders.append(2)
        g = np.zeros(14, dtype=np.int16)
        g[i] = 2                            # Z_i^2
        gens.append(g)
        orders.append(2)
    return np.array(gens, dtype=np.int16), orders


def enumerate_group(gens, orders):
    """All 4^7 group labels (16384 x 14), including identity."""
    ranges = [range(o) for o in orders]
    coeffs = np.array(list(itertools.product(*ranges)), dtype=np.int16)
    return (coeffs @ gens) % Q


def min_weight(labels):
    nz = (labels[:, :n] != 0) | (labels[:, n:] != 0)
    w = nz.sum(axis=1)
    w[0] = 99  # identity is first (all coefficients zero)
    return int(w.min())


def apply_local(gens, rng):
    for i in range(n):
        S = SP[rng.randrange(len(SP))]
        for g in gens:
            a, b = int(g[i]), int(g[n + i])
            g[i] = (S[0][0] * a + S[0][1] * b) % Q
            g[n + i] = (S[1][0] * a + S[1][1] * b) % Q


def apply_cz(gens, i, j, t, rng):
    for g in gens:
        ai, aj = int(g[i]), int(g[j])
        bi, bj = int(g[n + i]), int(g[n + j])
        g[i] = (ai + t * bj) % Q
        g[j] = (aj + t * bi) % Q


def random_circuit_search(a, trials, depth, rng):
    best = 0
    best_gens = None
    gens0, orders = product_generators(a)
    for t in range(trials):
        gens = gens0.copy()
        for _ in range(depth):
            apply_local(gens, rng)
            for _ in range(3):
                i, j = rng.sample(range(n), 2)
                apply_cz(gens, i, j, rng.randrange(1, Q), rng)
        labels = enumerate_group(gens, orders)
        mw = min_weight(labels)
        if mw > best:
            best = mw
            best_gens = gens.copy()
            if mw >= 4:
                return mw, gens
    return best, best_gens


if __name__ == '__main__':
    trials = int(sys.argv[1]) if len(sys.argv) > 1 else 200
    depth = int(sys.argv[2]) if len(sys.argv) > 2 else 30
    rng = random.Random(20261203)
    results = {}
    for a in range(0, n + 1):
        best, gens = random_circuit_search(a, trials, depth, rng)
        results[a] = {'best_min_weight': best,
                      'found': best >= 4,
                      'generators': gens.tolist() if best >= 4 else None}
        print(f"type a={a} (Z4^{a} x Z2^{2*(n-a)}): best min weight = {best}"
              + ("  FOUND" if best >= 4 else ""), flush=True)
    with open('../results/mixed_state_search.json', 'w') as f:
        json.dump(results, f)
