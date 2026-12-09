"""
Exact (rational) analysis of the level-2 LP for AME(n,d):
  marginals (M) + all purities (P), commutant ansatz.
Steps: exact RREF of [Aeq|beq]; if consistent, parametrize the solution space
and decide whether the linear inequalities lambda_t >= 0 (t=0..n) admit a point.
n<=8 -> at most 9 variables; small enough for exact vertex enumeration of the
polytope in the free parameters.
"""
from fractions import Fraction
from math import comb
from itertools import combinations
import sympy as sp


def e_k(t, n, k):
    s = 0
    for j in range(0, min(t, k) + 1):
        if 0 <= k - j <= n - t:
            s += (-1) ** j * comb(t, j) * comb(n - t, k - j)
    return s


def L_rows(n, d):
    A = [[0] * (n + 1) for _ in range(n + 1)]
    for k in range(n + 1):
        for m in range(n + 1):
            for a in range(0, min(k, m) + 1):
                if 0 <= m - a <= n - k:
                    A[k][m] += comb(k, a) * comb(n - k, m - a) * d ** (2 * n - (k + m - 2 * a))
    return A


def exact_system(n, d):
    K = n // 2
    rows = []
    rhs = []
    # marginal equations
    for a in range(0, K + 1):
        for b in range(0, K + 1):
            for i in range(0, min(a, b) + 1):
                for j in range(0, i + 1):
                    r = n - a - b + i
                    pref = d ** (a + b - 2 * i + 2 * r)
                    val = Fraction(1, d ** (a + b)) if j == 0 else Fraction(0)
                    row = [Fraction(0)] * (n + 1)
                    for m1 in range(0, a - i + 1):
                        for m2 in range(0, b - i + 1):
                            for m4 in range(0, r + 1):
                                m = j + m1 + m2 + m4
                                row[m] += Fraction(comb(a - i, m1) * comb(b - i, m2) * comb(r, m4), d ** (m1 + m2 + m4))
                    rows.append(row)
                    rhs.append(val / pref)
    # purity equations
    A = L_rows(n, d)
    for k in range(0, n + 1):
        pref = Fraction(d ** (2 * n - k))
        rows.append([Fraction(A[k][m]) / pref for m in range(n + 1)])
        rhs.append(Fraction(1, d ** min(k, n - k)) / pref)
    return rows, rhs


def decide(n, d, verbose=True):
    rows, rhs = exact_system(n, d)
    m = len(rows); nv = n + 1
    M = sp.Matrix([[sp.Rational(p.numerator, p.denominator) for p in row] + [sp.Rational(rhs[i].numerator, rhs[i].denominator)]
                   for i, row in enumerate(rows)])
    R, piv = M.rref()
    # check consistency
    rank = len(piv)
    consistent = True
    for i in range(rank, m):
        if any(R[i, c] != 0 for c in range(nv)) is False and R[i, nv] != 0:
            consistent = False
    # determine pivot columns
    pivcols = [c for c in piv if c < nv]
    free = [c for c in range(nv) if c not in pivcols]
    if verbose:
        print(f"n={n} d={d}: #eq={m}, vars={nv}, rank={len(piv)}, free vars={len(free)} {free}, consistent={consistent}")
    if not consistent:
        return {'consistent': False}
    # particular solution (free = 0) and null basis
    x0 = [sp.Rational(0)] * nv
    for i, c in enumerate(pivcols):
        x0[c] = R[i, nv]
    null = []
    for f in free:
        v = [sp.Rational(0)] * nv
        v[f] = sp.Rational(1)
        for i, c in enumerate(pivcols):
            v[c] = -R[i, f]
        null.append(v)
    return {'consistent': True, 'x0': x0, 'null': null, 'free': free, 'rank': len(pivcols), 'nv': nv}


def check_point(n, d, x):
    """exact check of all equations and inequalities at rational point x (list)"""
    rows, rhs = exact_system(n, d)
    ok_eq = all(sum(row[m] * x[m] for m in range(n + 1)) == rhs[i] for i, row in enumerate(rows))
    lam = [sum(e_k(t, n, k) * x[k] for k in range(n + 1)) for t in range(n + 1)]
    return ok_eq, lam


if __name__ == "__main__":
    for (n, d) in [(4, 2), (7, 2), (6, 4), (8, 4), (7, 4), (8, 8), (6, 2), (5, 2)]:
        info = decide(n, d)
        if info['consistent']:
            x0 = info['x0']; null = info['null']
            # try x0 exactly
            ok, lam = check_point(n, d, x0)
            print(f"   x0 feasible exactly: {ok and all(l >= 0 for l in lam)}; lambda={[str(l) for l in lam]}"
                  if n <= 5 else
                  f"   x0 eq_ok={ok}, min_lam={min(lam)}")
