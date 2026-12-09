"""
2-copy relaxation for AME(n,d): exact reduction to a small LP.

Object: Gamma >= 0 on H (x) H, H = (C^d)^(x n), with
  (i)  Tr_B Gamma = Tr_A Gamma = rho,
  (ii) rho has all m-party marginals = I/d^m for m = floor(n/2),
  (iii) Tr(F_S Gamma) = d^{-|S|} for all S with |S| <= floor(n/2),
where F_S = swap of copy A and copy B on the parties in S, identity elsewhere.
For the true 2-copy matrix Gamma = rho (x) rho of a pure AME state these hold:
Tr(F_S Gamma) = Tr(rho_S^2) = d^{-|S|}.

Claim used: the constraints are invariant under G = U(d)^n x| S_n acting
diagonally (same g on both copies), and averaging a feasible Gamma over G is
again feasible.  The commutant of the diagonal U(d)^n action on H(x)H is
span{ F_S : S subset [n] } (each party contributes span{I, F} on C^d(x)C^d).
S_n invariance then makes the coefficient c_S depend only on |S|.
Since F_S F_T = F_{S xor T} and F_S^2 = I, the F_S commute, and
Gamma = sum_S c_S F_S is PSD  <=>  lambda_chi = sum_S c_S chi(S) >= 0 for every
character chi in {+-1}^n.  With c_S = c_{|S|}, lambda depends only on
t = #(chi = -1): lambda_t = sum_k c_k e_k(t), e_k(t) = sum_j (-1)^j C(t,j)C(n-t,k-j).

Expectations: Tr(F_S F_T) = d^{2n - |S xor T|}, so
L_k := Tr(F_S Gamma) with |S|=k
     = sum_m c_m sum_a C(k,a)C(n-k,m-a) d^{2n-(k+m-2a)}.

LP: L_k = d^{-k} for k=0..floor(n/2);  lambda_t >= 0 for t=0..n.
Feasibility is necessary for AME(n,d).  (Level-2 relaxation; stricter than
level 1 because it adds the 5..n-party swap/purity moments.)
"""
import numpy as np
from math import comb
from fractions import Fraction

def e_k(t, n, k):
    s = 0
    for j in range(0, min(t, k) + 1):
        if 0 <= k - j <= n - t:
            s += (-1) ** j * comb(t, j) * comb(n - t, k - j)
    return s

def L_rows(n, d):
    """A[k][m] such that L_k = sum_m A[k][m] c_m (exact ints)."""
    A = [[0] * (n + 1) for _ in range(n + 1)]
    for k in range(n + 1):
        for m in range(n + 1):
            for a in range(0, min(k, m) + 1):
                if 0 <= m - a <= n - k:
                    A[k][m] += comb(k, a) * comb(n - k, m - a) * d ** (2 * n - (k + m - 2 * a))
    return A

def solve_lp(n, d, verbose=False):
    from scipy.optimize import linprog
    A = L_rows(n, d)
    kmax = n // 2
    # scale rows to O(1): divide row k by d^{2n-k}
    Aeq = np.array([[A[k][m] / d ** (2 * n - k) for m in range(n + 1)] for k in range(kmax + 1)], dtype=float)
    beq = np.array([d ** (-k) / d ** (2 * n - k) for k in range(kmax + 1)], dtype=float)
    P = np.array([[e_k(t, n, k) for k in range(n + 1)] for t in range(n + 1)], dtype=float)
    res = linprog(c=np.zeros(n + 1), A_ub=-P, b_ub=np.zeros(n + 1),
                  A_eq=Aeq, b_eq=beq, bounds=[(None, None)] * (n + 1), method='highs')
    if verbose:
        print(f"n={n} d={d}: status={res.status} {res.message}")
        if res.status == 0:
            print("   c =", np.round(res.x, 6))
            lam = P @ res.x
            print("   lambda_t =", np.round(lam, 6), " min =", lam.min())
            print("   eq resid =", np.round(Aeq @ res.x - beq, 12))
    return res, A, P

if __name__ == "__main__":
    cases = [(2,2,'exists'),(3,2,'exists'),(4,2,'NONEXIST'),(5,2,'exists'),(6,2,'exists'),
             (7,2,'NONEXIST'),(4,3,'exists'),(4,4,'exists'),(5,3,'?'),(6,3,'?'),
             (6,4,'exists'),(7,4,'?'),(8,4,'OPEN'),(8,8,'exists'),(7,3,'exists'),
             (3,3,'exists'),(10,10,'exists')]
    print("=== 2-copy LP feasibility (commutant reduction) ===")
    for n, d, tag in cases:
        res, A, P = solve_lp(n, d)
        feas = (res.status == 0)
        lam = P @ res.x if feas else None
        print(f"n={n:2d} d={d:2d} [{tag:9s}] feasible={feas}  "
              + (f"min lambda = {lam.min(): .3e}" if feas else ""))
