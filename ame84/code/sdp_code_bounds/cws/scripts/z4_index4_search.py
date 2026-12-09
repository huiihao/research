"""Search for a Z4 (Heisenberg-Weyl) [[7,1,4]]_4 stabilizer code.

A graph-state Lagrangian L = <X_i Z^{Gamma_i}> (i=1..7), |L|=4^7.
An index-4 subgroup S = ker(phi), phi: L -> Z4, phi(g_i)=a_i.
S is an abelian subgroup of order 4^6 with no -I; if min wt(S\{0}) >= 4,
then S is the stabilizer of a [[7,1,4]]_4 code (K=4, d>=4), which by
Huber-Grassl would give a pure ((7,4,4))_4 code / AME(8,4).

Labels: Pauli c in L <-> (Z-part = c Gamma mod 4, X-part = c), c in Z4^7.
Weight = #sites j with c_j != 0 or (c Gamma)_j != 0.
Kernel condition: c . a = 0 (mod 4).
"""
import itertools
import numpy as np
import random
import json
import sys

n = 7
Q = 4
ALL = np.array(list(itertools.product(range(Q), repeat=n)), dtype=np.int16)
W = None  # weights per Gamma
IDX = {tuple(v): i for i, v in enumerate(ALL)}


def weights(Gamma):
    C = ALL
    Z = (C @ Gamma) % Q
    nz = (C != 0) | (Z != 0)
    w = nz.sum(axis=1).astype(np.int16)
    w[0] = 99
    return w


def random_gamma(rng):
    G = np.zeros((n, n), dtype=np.int16)
    for i in range(n):
        for j in range(i + 1, n):
            v = rng.randrange(Q)
            G[i, j] = v
            G[j, i] = v
    return G


def kernel_min_weight(Gamma, a, w):
    """min weight over c != 0 with c.a == 0 mod 4"""
    dots = (ALL @ np.array(a, dtype=np.int16)) % Q
    mask = (dots == 0)
    mask[0] = False
    idxs = np.nonzero(mask)[0]
    if idxs.size == 0:
        return 99, None
    best = idxs[np.argmin(w[idxs])]
    return int(w[best]), ALL[best].tolist()


if __name__ == '__main__':
    trials = int(sys.argv[1]) if len(sys.argv) > 1 else 5000
    tries_a = int(sys.argv[2]) if len(sys.argv) > 2 else 16
    rng = random.Random(2026)
    best = 0
    found = []
    for t in range(trials):
        G = random_gamma(rng)
        w = weights(G)
        # quick full-Lagrangian min (not necessary but informative)
        for _ in range(tries_a):
            a = tuple(rng.randrange(Q) for _ in range(n))
            if all(x == 0 for x in a):
                continue
            mw, c = kernel_min_weight(G, a, w)
            if mw > best:
                best = mw
                print("trial", t, "new best kernel min weight", mw, flush=True)
                if mw < 4:
                    print("  Gamma=", G.tolist(), " a=", a, " c=", c, flush=True)
            if mw >= 4:
                rec = {'Gamma': G.tolist(), 'a': list(a), 'min_weight': mw,
                       'witness_c': c}
                found.append(rec)
                print("FOUND [[7,1,4]] candidate at trial", t, flush=True)
                print(json.dumps(rec), flush=True)
                break
        if len(found) >= 3:
            break
    print("done. trials", trials, "best kernel min weight", best, "found", len(found))
    with open('../results/z4_index4_candidates.json', 'w') as f:
        json.dump({'best': best, 'found': found}, f)
