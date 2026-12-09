"""
Corrected level-2 SDP:
  (M) 2-copy marginals on (T1,T2), |Ti| <= K: max-mixed product
  (P) ALL swap purities Tr(F_S Gamma) = d^{-min(|S|,n-|S|)}, k=0..n
In the commutant ansatz Gamma=sum_S c_S F_S (c_S=c_|S|):
  L_k = sum_m c_m A[k][m],  A[k][m]=sum_a C(k,a)C(n-k,m-a) d^{2n-(k+m-2a)}
  PSD <=> lambda_t = sum_k c_k e_k(t) >= 0, t=0..n.
We impose L_k = d^{-min(k,n-k)} for ALL k (not just k<=K).
"""
import numpy as np
from math import comb
from fractions import Fraction
from level2_full import e_k, constraints as marginal_cons

def L_rows(n, d):
    A = [[0]*(n+1) for _ in range(n+1)]
    for k in range(n+1):
        for m in range(n+1):
            for a in range(0, min(k,m)+1):
                if 0 <= m-a <= n-k:
                    A[k][m] += comb(k,a)*comb(n-k,m-a)*d**(2*n-(k+m-2*a))
    return A

def build(n, d):
    nvar = n+1
    rows, rhs = [], []
    for (a,b,i,j,val) in marginal_cons(n,d):
        r = n-a-b+i
        pref = d**(a+b-2*i+2*r)
        row = np.zeros(nvar)
        for m1 in range(0, a-i+1):
            for m2 in range(0, b-i+1):
                for m4 in range(0, r+1):
                    m = j+m1+m2+m4
                    row[m] += comb(a-i,m1)*comb(b-i,m2)*comb(r,m4)*d**(-(m1+m2+m4))
        rows.append(row); rhs.append(val/pref)
    A = L_rows(n,d)
    for k in range(0, n+1):
        pref = d**(2*n-k)
        rows.append(np.array([A[k][m]/pref for m in range(nvar)], dtype=float))
        rhs.append((Fraction(1, d**min(k,n-k)) / Fraction(pref)))
    Aeq = np.array(rows); beq = np.array([float(x) for x in rhs])
    P = np.array([[e_k(t,n,k) for k in range(nvar)] for t in range(n+1)], dtype=float)
    return Aeq, beq, P, A

def solve(n, d):
    from scipy.optimize import linprog
    Aeq, beq, P, A = build(n,d)
    res = linprog(c=np.zeros(n+1), A_ub=-P, b_ub=np.zeros(n+1),
                  A_eq=Aeq, b_eq=beq, bounds=[(None,None)]*(n+1), method='highs')
    return res, Aeq, beq, P

if __name__ == "__main__":
    cases = [(2,2,'exists'),(3,2,'exists'),(4,2,'NONEXIST'),(5,2,'exists'),(6,2,'exists'),
             (7,2,'NONEXIST'),(4,3,'exists'),(4,4,'exists'),(5,3,'?'),(6,3,'?'),
             (6,4,'exists'),(7,4,'?'),(8,4,'OPEN'),(8,8,'exists'),(7,3,'exists'),
             (3,3,'exists'),(4,6,'exists'),(5,4,'?'),(6,5,'?')]
    print("=== level-2 LP: marginals + ALL purities (corrected) ===")
    for n,d,tag in cases:
        res, Aeq, beq, P = solve(n,d)
        feas = (res.status==0)
        extra=""
        if feas:
            lam = P@res.x
            extra = f"  min_lam={lam.min(): .2e}  eq_res={np.abs(Aeq@res.x-beq).max():.1e}"
        print(f"n={n:2d} d={d:2d} [{tag:9s}] eq={Aeq.shape[0]:3d} feasible={feas}{extra}")
