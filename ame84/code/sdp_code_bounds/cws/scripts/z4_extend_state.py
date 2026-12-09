"""Try to extend purity-valid index-4 subgroups S' to a 3-uniform Z4 stabilizer
state S = S' + <h> of size 4^7 with min weight >= 4.

S' = ker(phi) for a graph Gamma and a in Z4^7 (size 4^6, min wt >= 4).
A low-weight normalizer witness p (commutes with S') is used as a seed:
h = p + l for random l in the graph Lagrangian L.  S' + <h> is abelian iff
h commutes with S' (true for p in N(S') and l in L).  We check the three
nonzero cosets h+S', 2h+S', 3h+S' for elements of weight <= 3.
"""
import itertools
import numpy as np
import json
import random

n = 7
Q = 4
ALL = np.array(list(itertools.product(range(Q), repeat=n)), dtype=np.int16)


def label(c, Gamma):
    c = np.array(c, dtype=np.int16)
    return np.concatenate([(c @ Gamma) % Q, c])


def Bmat(p, q):
    v, u = p[:n], p[n:]
    vp, up = q[:n], q[n:]
    return (int(v @ up) - int(u @ vp)) % Q


def weight(p):
    return int(np.sum((p[:n] != 0) | (p[n:] != 0)))


def kernel_basis(a):
    a = np.array(a, dtype=np.int16)
    i0 = next((i for i, x in enumerate(a) if x % 2 == 1), None)
    if i0 is None:
        return None
    basis = []
    for j in range(n):
        if j == i0:
            continue
        c = np.zeros(n, dtype=np.int16)
        c[i0] = a[j] % Q
        c[j] = (-a[i0]) % Q
        basis.append(c)
    return basis


def group_elements(basis, Gamma):
    out = []
    for coeff in itertools.product(range(Q), repeat=len(basis)):
        c = np.zeros(n, dtype=np.int16)
        for k, t in enumerate(coeff):
            c = (c + t * basis[k]) % Q
        out.append(label(c, Gamma))
    return out  # includes identity once; S' = set of all 4^6


if __name__ == '__main__':
    path = '../results/z4_index4_candidates.json'
    data = json.load(open(path))
    cands = data['found']
    rng = random.Random(7)
    for ci, rec in enumerate(cands):
        Gamma = np.array(rec['Gamma'], dtype=np.int16)
        a = rec['a']
        basis = kernel_basis(a)
        Sp = group_elements(basis, Gamma)
        wS = min(weight(p) for p in Sp if np.any(p))
        # graph generators g_i = (Gamma_i, e_i)
        gens_L = []
        for i in range(n):
            e = np.zeros(n, dtype=np.int16)
            e[i] = 1
            gens_L.append(np.concatenate([Gamma[i] % Q, e]))
        # full Lagrangian L = {c Gamma, c}
        L = [label(c, Gamma) for c in ALL]
        # choose a normalizer seed: reuse the witness from the verify script
        witnesses = [
            ((0, 0, 2, 0, 0, 2, 0), (0, 0, 2, 0, 0, 2, 0)),
            ((1, 1, 0, 2, 0, 0, 0), (2, 2, 0, 3, 0, 0, 0)),
            ((0, 0, 0, 0, 0, 0, 0), (0, 2, 2, 0, 0, 0, 0)),
        ]
        p = np.concatenate([np.array(witnesses[ci][0]), np.array(witnesses[ci][1])])
        # verify p commutes with S'
        comm = all(Bmat(p, s) == 0 for s in Sp)
        inL = all(Bmat(p, g) == 0 for g in gens_L)
        print(f"candidate {ci}: min_wt_S'={wS} p_commutes={comm} p_in_L={inL}")
        if not comm:
            print("  witness does not commute; skip")
            continue
        best = 0
        found = None
        Sp_arr = np.array(Sp, dtype=np.int16)
        S_set = set(map(tuple, Sp_arr.tolist()))

        def coset_min(th):
            M = (th + Sp_arr) % Q
            nz = (M[:, :n] != 0) | (M[:, n:] != 0)
            return int(nz.sum(axis=1).min())

        # h = p + l, l in L. L has 4^7 elements; sample or full?
        idxs = list(range(len(L)))
        rng.shuffle(idxs)
        for trial, li in enumerate(idxs[:2000]):
            h = (p + L[li]) % Q
            # need h of order 4 and h not in S' for a maximal abelian S of size 4^7
            if np.all((2 * h) % Q == 0):
                continue
            if tuple(h.tolist()) in S_set:
                continue
            # check the three nonzero cosets
            mw = min(coset_min((t * h) % Q) for t in range(1, Q))
            if mw > best:
                best = mw
            if mw >= 4:
                found = (trial, li, h.tolist())
                break
        print(f"  best extension coset min weight = {best}; found={found is not None}")
        if found:
            print("  FOUND 3-uniform Z4 stabilizer state extension:", found)
