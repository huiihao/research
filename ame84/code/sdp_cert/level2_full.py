"""
Level-2 SDP with ALL operator-marginal equations.

Full level-2 relaxation for AME(n,d):
  Gamma >= 0 on H (x) H, H=(C^d)^n, with
  (M) for all T1,T2 subset [n], |T1|,|T2| <= K=floor(n/2):
        Tr_{A:T1^c, B:T2^c} Gamma = (I/d^|T1|) (x) (I/d^|T2|).
For the true Gamma = rho (x) rho this holds.  (M) with T1=T2=S implies
Tr(F_S Gamma)=d^{-|S|}, the "5..n party purity" constraints.

Symmetry reduction: constraints are invariant under diagonal G=U(d)^n x| S_n.
Averaging a feasible Gamma over G gives a feasible Gamma in the commutant of
the diagonal U(d)^n action, span{F_S}, and S_n invariance makes c_S=c_{|S|}.
PSD  <=>  lambda_t = sum_k c_k e_k(t) >= 0, t=0..n.

Marginal coefficient: for T1,T2 with |T1|=a,|T2|=b, |T1 cap T2|=i, and
U subset T1 cap T2 of size j, the coefficient of (x)_{p in U} F_p (x) I is
  C(a,b,i,j) = d^{a+b-2i+2r} sum_{m1,m2,m4} c_{j+m1+m2+m4}
               C(a-i,m1) C(b-i,m2) C(r,m4) d^{-(m1+m2+m4)},
  r = n-a-b+i.
Constraints: C(a,b,i,0)=d^{-(a+b)} for all 0<=a,b<=K, 0<=i<=min(a,b);
             C(a,b,i,j)=0 for 1<=j<=i.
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

def C_coeff(a, b, i, j, n, d, c):
    """Exact C(a,b,i,j) as Fraction given c list of Fractions (len n+1)."""
    r = n - a - b + i
    pref = Fraction(d) ** (a + b - 2 * i + 2 * r)
    total = Fraction(0)
    for m1 in range(0, a - i + 1):
        for m2 in range(0, b - i + 1):
            for m4 in range(0, r + 1):
                m = j + m1 + m2 + m4
                total += c[m] * comb(a - i, m1) * comb(b - i, m2) * comb(r, m4) * Fraction(1, d) ** (m1 + m2 + m4)
    return pref * total

def constraints(n, d):
    """Return list of (a,b,i,j,rhs) exact constraints on c_0..c_n (Fractions)."""
    K = n // 2
    cons = []
    for a in range(0, K + 1):
        for b in range(0, K + 1):
            for i in range(0, min(a, b) + 1):
                for j in range(0, i + 1):
                    rhs = Fraction(1, d ** (a + b)) if j == 0 else Fraction(0)
                    cons.append((a, b, i, j, rhs))
    return cons

def solve_lp(n, d, verbose=False):
    from scipy.optimize import linprog
    K = n // 2
    cons = constraints(n, d)
    nvar = n + 1
    # Build rows numerically with scaling: row divided by d^{a+b-2i+2r} (prefactor)
    rows = []
    rhs = []
    for (a, b, i, j, val) in cons:
        r = n - a - b + i
        pref = d ** (a + b - 2 * i + 2 * r)
        row = np.zeros(nvar)
        for m1 in range(0, a - i + 1):
            for m2 in range(0, b - i + 1):
                for m4 in range(0, r + 1):
                    m = j + m1 + m2 + m4
                    row[m] += comb(a - i, m1) * comb(b - i, m2) * comb(r, m4) * d ** (-(m1 + m2 + m4))
        rows.append(row)
        rhs.append(float(val) / pref)   # divide equation by pref
    Aeq = np.array(rows)
    beq = np.array(rhs)
    P = np.array([[e_k(t, n, k) for k in range(nvar)] for t in range(n + 1)], dtype=float)
    res = linprog(c=np.zeros(nvar), A_ub=-P, b_ub=np.zeros(n + 1),
                  A_eq=Aeq, b_eq=beq, bounds=[(None, None)] * nvar, method='highs')
    if verbose:
        print(f"n={n} d={d}  constraints={len(cons)} vars={nvar}: {res.status} {res.message}")
    return res, Aeq, beq, P, cons

if __name__ == "__main__":
    cases = [(2,2,'exists'),(3,2,'exists'),(4,2,'NONEXIST'),(5,2,'exists'),(6,2,'exists'),
             (7,2,'NONEXIST'),(4,3,'exists'),(4,4,'exists'),(5,3,'?'),(6,3,'?'),
             (6,4,'exists'),(7,4,'?'),(8,4,'OPEN'),(8,8,'exists'),(7,3,'exists'),
             (3,3,'exists'),(4,6,'exists')]
    print("=== level-2 LP with full product-marginal equations ===")
    for n, d, tag in cases:
        res, Aeq, beq, P, cons = solve_lp(n, d)
        feas = (res.status == 0)
        extra = ""
        if feas:
            lam = P @ res.x
            extra = f" min_lam={lam.min(): .3e} max_eq_res={np.abs(Aeq @ res.x - beq).max(): .2e}"
        print(f"n={n:2d} d={d:2d} [{tag:9s}] eqs={len(cons):3d} feasible={feas}{extra}")
