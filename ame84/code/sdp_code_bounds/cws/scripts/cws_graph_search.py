"""CWS search for ((7,4,4))_4, step 1: graph-state word stabilizers.

Graph state on n=7 ququarts with symmetric zero-diagonal adjacency Gamma over Z4.
Generator i has label (Z-part = Gamma[i,:], X-part = e_i).
Span element for coefficient vector c: (c @ Gamma mod 4, c).
Weight = number of sites j with c_j != 0 or (c Gamma)_j != 0.
We search for Gamma whose stabilizer has minimum nonzero weight >= 4
(necessary for the diagonal KL condition of a pure code).
"""
import itertools
import numpy as np
import random
import sys
import json

n = 7
Q = 4
ALL = np.array(list(itertools.product(range(Q), repeat=n)), dtype=np.int8)  # 4^7 x 7
idx_of = {tuple(v): i for i, v in enumerate(ALL)}


def min_weight(Gamma):
    C = ALL.astype(np.int16)
    Z = (C @ Gamma.astype(np.int16)) % Q
    nz = (C != 0) | (Z != 0)
    w = nz.sum(axis=1)
    w[0] = 99
    return int(w.min()), w


def random_gamma(rng):
    G = np.zeros((n, n), dtype=np.int8)
    for i in range(n):
        for j in range(i + 1, n):
            v = rng.randrange(Q)
            G[i, j] = v
            G[j, i] = v
    return G


if __name__ == '__main__':
    trials = int(sys.argv[1]) if len(sys.argv) > 1 else 20000
    rng = random.Random(12345)
    best = 0
    valid = []
    for t in range(trials):
        G = random_gamma(rng)
        mw, _ = min_weight(G)
        if mw > best:
            best = mw
            print("trial", t, "new best min weight", mw, flush=True)
            print(G.tolist(), flush=True)
        if mw >= 4:
            valid.append(G.tolist())
            print("FOUND valid graph at trial", t, flush=True)
            print(G.tolist(), flush=True)
            if len(valid) >= 5:
                break
    print("done. trials", trials, "best", best, "num valid", len(valid))
    with open('../results/graph_states_valid.json', 'w') as f:
        json.dump(valid, f)
