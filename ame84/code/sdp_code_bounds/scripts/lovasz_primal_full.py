"""Full symmetry-reduced Lovasz primal, with row-sum and Knill-Laflamme
constraints, generalised alphabet size q and local dimension D.

Primal (K=1, pure, general q):
  variables x[i,j,t,p] on II(q,n)
  (P0) x[0,0,0,0]=1, x[i,0,0,0]=x[i,i,i,i]
  (P1) x=0 for pure-code zero set; optionally x=0 for t-p odd (qubit only)
  (P2) for k=0..n: sum_{i+j-t-p=k} gamma x = D^n * gamma(i,0,0,0) x[i,0,0,0]
  (P3) for j=0..delta-1: D^{-n} sum_i K_j(i;n,q) gamma(i,0,0,0) x[i,0,0,0]
                        = gamma(j,0,0,0) x[j,0,0,0]
  (P4) Terwilliger blocks PSD.
"""
import math, sys
import numpy as np
import cvxpy as cp
from terwilliger_lovasz import II, blocks_list, gamma_coef, alpha_coef, binom


def krawtchouk(j, i, n, q):
    s = 0
    for al in range(j + 1):
        s += ((-1) ** al) * (q - 1) ** (j - al) * binom(i, al) * binom(n - i, j - al)
    return s


def solve_full(n, q, D, delta, parity_zero, solver='CLARABEL', verbose=False):
    keys = II(q, n)
    pure_zero = lambda i, j, t, p: bool({i, j, i + j - t - p} & set(range(1, delta)))
    fixed_zero = {}
    for key in keys:
        i, j, t, p = key
        z = pure_zero(i, j, t, p)
        if parity_zero and ((t - p) % 2 == 1):
            z = True
        fixed_zero[key] = z
    free = [k for k in keys if not fixed_zero[k]]
    fidx = {key: m for m, key in enumerate(free)}
    x = cp.Variable(len(free), name='x')
    def X(key):
        return 0.0 if fixed_zero[key] else x[fidx[key]]

    cons = []
    cons.append(X((0, 0, 0, 0)) == 1)
    for i in range(n + 1):
        cons.append(X((i, 0, 0, 0)) == X((i, i, i, i)))
    # (P2) row sums
    for k in range(n + 1):
        lhs = 0.0
        for (i, j, t, p) in keys:
            if i + j - t - p == k and not fixed_zero[(i, j, t, p)]:
                lhs = lhs + gamma_coef(i, j, t, p, n, q) * x[fidx[(i, j, t, p)]]
        cons.append(lhs == D ** n * gamma_coef(k, 0, 0, 0, n, q) * X((k, 0, 0, 0)))
    # (P3) Knill-Laflamme / MacWilliams
    for j in range(delta):
        lhs = 0.0
        for i in range(n + 1):
            kk = krawtchouk(j, i, n, q)
            if kk != 0:
                lhs = lhs + kk * gamma_coef(i, 0, 0, 0, n, q) * X((i, 0, 0, 0))
        cons.append(lhs * D ** (-n) == gamma_coef(j, 0, 0, 0, n, q) * X((j, 0, 0, 0)))

    blocks = []
    for (a, k) in blocks_list(n):
        m = n + a - 2 * k + 1
        B = np.zeros((m, m), dtype=object)
        for ii in range(m):
            i = k + ii
            for jj in range(m):
                j = k + jj
                expr = 0.0
                for t in range(max(0, i + j - n), min(i, j) + 1):
                    for p in range(t + 1):
                        key = (i, j, t, p)
                        if key in fidx:
                            ac = alpha_coef(i, j, t, p, a, k, n, q)
                            if ac != 0:
                                expr = expr + ac * x[fidx[key]]
                B[ii, jj] = expr
        blocks.append(B)
    for B in blocks:
        cons.append(cp.bmat(B) >> 0)

    prob = cp.Problem(cp.Minimize(0), cons)
    try:
        if solver.upper() == 'SCS':
            prob.solve(solver='SCS', verbose=verbose, eps=1e-7, max_iters=200000)
        else:
            prob.solve(solver=solver, verbose=verbose)
    except Exception as e:
        print("solver exception:", type(e).__name__, e)
        return None
    print(f"FULL PRIMAL n={n} q={q} D={D} delta={delta} parity_zero={parity_zero}")
    print(f"  status={prob.status} free={len(free)} blocks={len(blocks)} "
          f"blockdim={sum(b.shape[0] for b in blocks)}")
    if x.value is not None:
        # residuals of equalities (manual, skipping bools)
        res = []
        for c in cons:
            if isinstance(c, bool):
                continue
            try:
                v = c.violation()
                if v is not None:
                    res.append(float(np.max(np.abs(np.asarray(v)))))
            except Exception:
                pass
        mins = []
        for B in blocks:
            M = np.array([[float(v.value) if hasattr(v, 'value') else float(v) for v in row] for row in B])
            mins.append(float(np.linalg.eigvalsh((M + M.T) / 2)[0]))
        print("  max equality residual %.2e | min block eigenvalue %.2e"
              % (max(res) if res else 0.0, min(mins)))
    return prob.status


if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--n', type=int, required=True)
    ap.add_argument('--q', type=int, required=True)
    ap.add_argument('--D', type=int, required=True)
    ap.add_argument('--delta', type=int, required=True)
    ap.add_argument('--parity', type=int, default=0)
    ap.add_argument('--solver', default='CLARABEL')
    a = ap.parse_args()
    solve_full(a.n, a.q, a.D, a.delta, bool(a.parity), solver=a.solver)
