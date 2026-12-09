"""Verify Z4 [[7,1,4]] candidates: compute the normalizer distance.

Given a graph Gamma and a in Z4^7, S = ker(phi) = {c : c.a = 0 mod 4} lifted to
Pauli labels (c Gamma mod 4, c).  |S| = 4^6, code dimension 4.
The code distance is min wt(N(S) \ S), N(S) = {p : B(p,s) = 0 mod 4 for all s in S}.
B((v,u),(v',u')) = v.u' - u.v' mod 4  (commutation phase i^B).
We enumerate all weight<=3 Pauli errors and check whether any commutes with S.
"""
import itertools
import numpy as np
import json
import sys

n = 7
Q = 4
ALL = np.array(list(itertools.product(range(Q), repeat=n)), dtype=np.int16)


def label(c, Gamma):
    c = np.array(c, dtype=np.int16)
    return np.concatenate([(c @ Gamma) % Q, c])  # (Z-part, X-part), length 14


def Bmat(p, q):
    # B((v,u),(v',u')) = v.u' - u.v' mod 4
    v, u = p[:n], p[n:]
    vp, up = q[:n], q[n:]
    return (int(v @ up) - int(u @ vp)) % Q


def kernel_basis(a):
    a = np.array(a, dtype=np.int16)
    # find a unit coordinate
    i0 = None
    for i, x in enumerate(a):
        if x % 2 == 1:
            i0 = i
            break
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


def weight(p):
    v, u = p[:n], p[n:]
    return int(np.sum((v != 0) | (u != 0)))


def errors_up_to_3():
    out = []
    for w in range(1, 4):
        for supp in itertools.combinations(range(n), w):
            for vals in itertools.product(range(1, Q), repeat=w):
                # local (v_i,u_i) with at least one nonzero; enumerate all 15
                pass
    # easier: enumerate all local pairs with nonzero and choose supports
    locals_ = [(v, u) for v in range(Q) for u in range(Q) if (v, u) != (0, 0)]
    for w in range(1, 4):
        for supp in itertools.combinations(range(n), w):
            for loc in itertools.product(locals_, repeat=w):
                v = np.zeros(n, dtype=np.int16)
                u = np.zeros(n, dtype=np.int16)
                for i, (vi, ui) in zip(supp, loc):
                    v[i] = vi
                    u[i] = ui
                out.append((v, u))
    return out


if __name__ == '__main__':
    path = sys.argv[1] if len(sys.argv) > 1 else '../results/z4_index4_candidates.json'
    data = json.load(open(path))
    cands = data.get('found', [])
    print("candidates:", len(cands))
    errs = errors_up_to_3()
    print("errors up to weight 3:", len(errs))
    for ci, rec in enumerate(cands):
        Gamma = np.array(rec['Gamma'], dtype=np.int16)
        a = rec['a']
        basis = kernel_basis(a)
        if basis is None:
            print(ci, "no unit coordinate; skip")
            continue
        gens = [label(c, Gamma) for c in basis]
        # verify S is isotropic and min weight
        iso = all(Bmat(gens[i], gens[j]) == 0 for i in range(len(gens)) for j in range(len(gens)))
        # min weight of S: enumerate kernel
        wmin = 99
        for coeff in itertools.product(range(Q), repeat=len(basis)):
            c = np.zeros(n, dtype=np.int16)
            for k, t in enumerate(coeff):
                c = (c + t * basis[k]) % Q
            if not np.any(c):
                continue
            wmin = min(wmin, weight(label(c, Gamma)))
        # normalizer check: find weight<=3 errors commuting with all generators
        witness = None
        for (v, u) in errs:
            p = np.concatenate([v, u])
            if all(Bmat(p, g) == 0 for g in gens):
                witness = (v.tolist(), u.tolist(), weight(p))
                break
        print(f"candidate {ci}: isotropic={iso} min_wt_S={wmin} "
              f"low_weight_normalizer={witness is not None}"
              + (f" witness={witness}" if witness else ""))
