"""
McFarland difference sets with q=2, s=3 in groups of order 256.

Parameters (McFarland 1973):
   v = q^{s+1}[(q^{s+1}-1)/(q-1) + 1],  k = q^s (q^{s+1}-1)/(q-1),
   lambda = q^s (q^s-1)/(q-1),  n = q^{2s}.
For q=2, s=3:  (v,k,lambda,n) = (256, 120, 56, 64), i.e. a Menon design.

Construction:
   E = GF(2)^4 (additive, order 16), hyperplanes H_1..H_15 (3-dim subspaces).
   K = any group of order 16, with nonidentity elements a_1..a_15.
   G = E x K,  D = union_i (H_i x {a_i})  (size 15*8 = 120).
   D is a (256,120,56) difference set for every bijection H_i <-> a_i.
   The developed design N[g,h] = 1[h g^{-1} in D] has
       N N^T = (k-lambda) I + lambda J = 64 I + 56 J,
   and H = 2N - J is a regular Hadamard matrix of order 256
   (row sum 2k - v = -16).
"""
import numpy as np
import core
from bush_groups import (make_z16, make_abelian, make_d16, make_q16,
                         make_sd16, make_modular16, sanity_group)


def hyperplanes_gf2_4():
    """The 15 hyperplanes (3-dim subspaces) of GF(2)^4, as sorted tuples."""
    planes, seen = [], set()
    for f in range(1, 16):
        H = tuple(sorted(x for x in range(16) if bin(f & x).count('1') % 2 == 0))
        if H not in seen:
            seen.add(H)
            planes.append(H)
    assert len(planes) == 15 and all(len(H) == 8 for H in planes)
    return planes


def make_G_EK(elsK, mulK, invK):
    """G = E x K with E = GF(2)^4 additive. Elements are tuples (e,k).
    Enumerated with e fastest: index = 16*ik + e."""
    def mul(a, b):
        return (a[0] ^ b[0], mulK(a[1], b[1]))
    def inv(a):
        return (a[0], invK(a[1]))
    els = [(e, k) for k in elsK for e in range(16)]
    idx = {x: i for i, x in enumerate(els)}
    assert len(idx) == 256
    return els, idx, mul, inv


def mcfarland_D(planes, elsK, assignment=None):
    """D = union_i H_i x {a_i}; assignment is a permutation of the 15 nonidentity
    elements of K giving a_i for hyperplane i."""
    eK = elsK[0]
    nid = [k for k in elsK if k != eK]
    assert len(nid) == 15
    if assignment is None:
        assignment = list(range(15))
    assert sorted(assignment) == list(range(15))
    D = set()
    for i, H in enumerate(planes):
        a = nid[assignment[i]]
        for x in H:
            D.add((x, a))
    assert len(D) == 120
    return D


def build_mcfarland_H(D, els, idx, mul, inv):
    n = 256
    N = np.zeros((n, n), dtype=np.int64)
    Dset = D
    for j, h in enumerate(els):
        for i, g in enumerate(els):
            if mul(h, inv(g)) in Dset:
                N[i, j] = 1
    H = 2 * N - 1
    return H, N


def verify_difference_set(D, els, idx, mul, inv, k=120, lam=56):
    from collections import Counter
    cnt = Counter()
    Dl = list(D)
    for a in Dl:
        for b in Dl:
            g = mul(a, inv(b))
            cnt[g] += 1
    e = els[0]
    ok = (cnt[e] == k) and all(cnt[g] == lam for g in els if g != e)
    worst = min(cnt[g] for g in els if g != e) if len(cnt) else None
    return ok, worst, max(cnt[g] for g in els if g != e)


K_GROUPS = {
    'Z16': make_z16(),
    'Z8xZ2': make_abelian([8, 2]),
    'Z4xZ4': make_abelian([4, 4]),
    'Z4xZ2xZ2': make_abelian([4, 2, 2]),
    'Z2^4': make_abelian([2, 2, 2, 2]),
    'D16': make_d16(),
    'Q16': make_q16(),
    'SD16': make_sd16(),
    'M16': make_modular16(),
}


if __name__ == '__main__':
    planes = hyperplanes_gf2_4()
    print("hyperplanes:", len(planes), "sizes", {len(H) for H in planes})
    for name, (elsK, mulK, invK) in K_GROUPS.items():
        assert sanity_group(mulK, invK, elsK), name
        els, idx, mul, inv = make_G_EK(elsK, mulK, invK)
        D = mcfarland_D(planes, elsK)
        ds_ok, wmin, wmax = verify_difference_set(D, els, idx, mul, inv)
        H, N = build_mcfarland_H(D, els, idx, mul, inv)
        had_ok = bool(np.array_equal(H @ H.T, 256 * np.eye(256, dtype=np.int64)))
        rowsums = set(H.sum(axis=1).tolist())
        print(f"[K={name}] difference set (256,120,56): {ds_ok} (counts min/max {wmin}/{wmax}); "
              f"HH^T=256I: {had_ok}; row sums: {rowsums}")
        core.summarize(H, f"McFarland q=2,s=3, K={name}")
