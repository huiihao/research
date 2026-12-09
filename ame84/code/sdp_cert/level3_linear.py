"""
Level-3 linear constraints in the S_n-invariant subspace, exact consistency test.

Variables c_m indexed by multisets of S_3 elements, m=(m0..m5), sum=n (1287 for n=8).
Constraints (all valid for a true AME state, in the invariant reduction):
 (P) pair marginal of copies (1,2) equals the unique level-2 invariant point Gamma_2*:
     coefficient of F_S, |S|=k, is c2_k.
 (C) 3-cycle moments Tr(C_S Gamma_3) = d^{-2 min(k,n-k)}, k=|S|, for both cycle orientations.
If this linear system is inconsistent, the level-3 SDP (which contains these constraints)
is infeasible -> no AME(n,d).
Group elements: 0=id, 1=(12) [fixes copy 3], 2=(13), 3=(23), 4=(123), 5=(132).
Pair marginal weights: p in S -> {(12):d, 3-cycles:1} (F part);
                       p notin S -> {id:d, (13):1, (23):1} (I part).
3-cycle weights: Tr(P_cycle P_gamma) = d^{cycles(cycle*gamma)}; Tr(P_gamma)=d^{cycles(gamma)}.
"""
import numpy as np
from math import comb
from fractions import Fraction
from itertools import product
from exact_level2 import decide, check_point

# cycle counts of S_3 elements (as permutations of 3 copies)
CYC = {0:3, 1:2, 2:2, 3:2, 4:1, 5:1}

def poly_mul(p, q, deg_max):
    r = {}
    for e1, v1 in p.items():
        for e2, v2 in q.items():
            e = tuple(a+b for a, b in zip(e1, e2))
            if sum(e) <= deg_max:
                r[e] = r.get(e, 0) + v1*v2
    return r

def poly_pow(p, m, deg_max):
    r = {tuple([0]*6): 1}
    for _ in range(m):
        r = poly_mul(r, p, deg_max)
    return r

def monomials(n):
    ms = []
    for m0 in range(n+1):
        for m1 in range(n-m0+1):
            for m2 in range(n-m0-m1+1):
                for m3 in range(n-m0-m1-m2+1):
                    for m4 in range(n-m0-m1-m2-m3+1):
                        m5 = n-m0-m1-m2-m3-m4
                        ms.append((m0, m1, m2, m3, m4, m5))
    return ms

def build(n, d, cycle_inv=False):
    ms = monomials(n)
    idx = {m: i for i, m in enumerate(ms)}
    N = len(ms)
    rows = []
    rhs = []
    # pair marginal: A (p in S) = d*x1 + x4 + x5 ; B (p notin S) = d*x0 + x2 + x3
    A = {tuple(1 if i == j else 0 for i in range(6)): (d if j == 1 else 1) for j in [1, 4, 5]}
    B = {tuple(1 if i == j else 0 for i in range(6)): (d if j == 0 else 1) for j in [0, 2, 3]}
    lam2, _ = check_point(n, d, decide(n, d, verbose=False)['x0'])
    for k in range(n+1):
        poly = poly_mul(poly_pow(A, k, n), poly_pow(B, n-k, n), n)
        row = np.zeros(N)
        for m, v in poly.items():
            if sum(m) == n:
                row[idx[m]] = v
        rows.append(row); rhs.append(float(lam2[k]) if False else None)
    # NOTE: the pair-marginal coefficient of F_S is c2_k? Check: Gamma_2* = sum_k c2_k G_k,
    # so coefficient of each F_S with |S|=k IS c2_k. Use the exact c vector.
    info = decide(n, d, verbose=False)
    c2 = [float(v) for v in info['x0']]
    rhs = [c2[k] for k in range(n+1)]
    # 3-cycle moments
    hI = {j: d**CYC[j] for j in range(6)}
    # choose cycle = 4=(123). cycle*gamma: multiply permutations; need cycle type.
    # (123)*(12) etc. We know the cycle type of the product: even*even=even, odd*odd=even, etc.
    # For gamma in {0,1,2,3}: odd -> product odd -> transposition (c=2), except gamma=0 -> cycle (c=1)
    # For gamma in {4,5}: even; product even: compute explicitly with permutation tuples.
    perms = {0:(0,1,2),1:(1,0,2),2:(2,1,0),3:(0,2,1),4:(2,0,1),5:(1,2,0)}
    # define product (cycle o gamma)(i) = cycle[gamma[i]]
    def comp(p,q): return tuple(p[q[i]] for i in range(3))
    def cyc(p):
        seen=set(); c=0
        for i in range(3):
            if i not in seen:
                c+=1; j=i
                while j not in seen:
                    seen.add(j); j=p[j]
        return c
    cyc4 = perms[4]
    cyc5 = perms[5]
    H_S = {}
    for g in range(6):
        cc = cyc(comp(cyc4, perms[g]))
        H_S[g] = d**cc
    H_Si = {}
    for g in range(6):
        cc = cyc(comp(cyc5, perms[g]))
        H_Si[g] = d**cc
    def poly_from_weights(w):
        return {tuple(1 if i==j else 0 for i in range(6)): w[j] for j in range(6)}
    for orient, wS in (('cycle', H_S), ('inverse', H_Si)):
        pS = poly_from_weights(wS)
        pI = poly_from_weights(hI)
        for k in range(n+1):
            poly = poly_mul(poly_pow(pS, k, n), poly_pow(pI, n-k, n), n)
            row = np.zeros(N)
            for m, v in poly.items():
                if sum(m) == n:
                    row[idx[m]] = v
            rows.append(row)
            rhs.append(d**(-2*min(k, n-k)))
    Aeq = np.array(rows); beq = np.array(rhs, dtype=float)
    return Aeq, beq, ms

if __name__ == "__main__":
    for (n, d) in [(8,4), (6,4), (7,2), (8,2)]:
        A, b, ms = build(n, d)
        # rank / consistency (float first)
        r = np.linalg.matrix_rank(A)
        aug = np.hstack([A, b[:, None]])
        ra = np.linalg.matrix_rank(aug)
        # least squares residual
        x, res, rank, sv = np.linalg.lstsq(A, b, rcond=None)
        resid = np.linalg.norm(A@x - b)
        print(f"n={n} d={d}: eqs={A.shape[0]} vars={A.shape[1]} rank(A)={r} rank([A|b])={ra} lstsq_resid={resid:.3e}")
