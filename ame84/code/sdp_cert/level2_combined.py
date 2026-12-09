"""
Combined level-2 SDP:
  (M) 2-copy marginals on (T1,T2), |Ti| <= K : max-mixed product
  (P) swap purities Tr(F_S Gamma) = d^{-min(|S|, n-|S|)} for ALL S
Both are valid for the true Gamma = rho (x) rho of a pure AME state.
(P) with |S|>K is NOT implied by (M) and is what rules out the fully mixed
product point.  In the commutant basis c_S = c_{|S|}:
  L_k := Tr(F_S Gamma), |S|=k = sum_m c_m A[k][m],  A[k][m] as before.
Exact LP feasibility: 5(equalities) + 105(marginals) + PSD(9 scalar).
"""
import numpy as np
from math import comb
from fractions import Fraction
from level2_full import e_k, C_coeff, constraints as marginal_cons

def L_rows(n, d):
    A = [[0]*(n+1) for _ in range(n+1)]
    for k in range(n+1):
        for m in range(n+1):
            for a in range(0, min(k,m)+1):
                if 0 <= m-a <= n-k:
                    A[k][m] += comb(k,a)*comb(n-k,m-a)*d**(2*n-(k+m-2*a))
    return A

def solve_combined(n, d, verbose=False):
    from scipy.optimize import linprog
    K = n//2
    nvar = n+1
    rows, rhs = [], []
    # --- marginal equations (M)
    for (a,b,i,j,val) in marginal_cons(n,d):
        r = n-a-b+i
        pref = d**(a+b-2*i+2*r)
        row = np.zeros(nvar)
        for m1 in range(0, a-i+1):
            for m2 in range(0, b-i+1):
                for m4 in range(0, r+1):
                    m = j+m1+m2+m4
                    row[m] += comb(a-i,m1)*comb(b-i,m2)*comb(r,m4)*d**(-(m1+m2+m4))
        rows.append(row); rhs.append(float(val)/pref)
    # --- purity equations (P) for k=0..K  (k>K follows by complement symmetry)
    A = L_rows(n,d)
    for k in range(0, K+1):
        pref = d**(2*n-k)
        rows.append(np.array([A[k][m]/pref for m in range(nvar)], dtype=float))
        rhs.append(d**(-min(k, n-k))/pref)
    Aeq = np.array(rows); beq = np.array(rhs)
    P = np.array([[e_k(t,n,k) for k in range(nvar)] for t in range(n+1)], dtype=float)
    res = linprog(c=np.zeros(nvar), A_ub=-P, b_ub=np.zeros(n+1),
                  A_eq=Aeq, b_eq=beq, bounds=[(None,None)]*nvar, method='highs')
    if verbose:
        print(f"n={n} d={d}: {res.status} {res.message}  (#eqs={len(rows)})")
        if res.status == 0:
            print("  c=", np.round(res.x,8)); print("  lam=", np.round(P@res.x,10))
    return res, Aeq, beq, P

if __name__ == "__main__":
    cases = [(2,2,'exists'),(3,2,'exists'),(4,2,'NONEXIST'),(5,2,'exists'),(6,2,'exists'),
             (7,2,'NONEXIST'),(4,3,'exists'),(4,4,'exists'),(5,3,'?'),(6,3,'?'),
             (6,4,'exists'),(7,4,'?'),(8,4,'OPEN'),(8,8,'exists'),(7,3,'exists'),
             (3,3,'exists'),(4,6,'exists')]
    print("=== level-2 LP: marginals (M) + all-size purities (P) ===")
    for n,d,tag in cases:
        res, Aeq, beq, P = solve_combined(n,d)
        feas = (res.status==0)
        extra=""
        if feas:
            lam = P@res.x
            extra = f"  min_lam={lam.min(): .2e}  eq_res={np.abs(Aeq@res.x-beq).max():.1e}"
        print(f"n={n:2d} d={d:2d} [{tag:9s}] eq={Aeq.shape[0]:3d} feasible={feas}{extra}")
