"""General-K symmetry-reduced Lovasz-type relaxation, weight-only version.

Valid for a qudit code ((n,K,delta))_D after replacing 2^n -> D^n and using
Q=D^2 Krawtchouk polynomials.  Only group-independent constraints are kept:
  pure-code zeros (Hamming-weight based),
  x[0,0,0,0]=1, x[i,0,0,0]=x[i,i,i,i],
  row sums  sum_{i+j-t-p=k} gamma x = (D^n/K) gamma(k,0,0,0) x[k,0,0,0],
  Knill-Laflamme  K D^{-n} sum_i K_j(i;n,Q) gamma(i,0,0,0) x[i,0,0,0]
                  = gamma(j,0,0,0) x[j,0,0,0]  for 1<=j<delta,
  Terwilliger blocks PSD.
Optionally adds the qubit anticommutation zeros x=0 for t-p odd (--parity 1;
valid only for qubit codes).
Row-normalised equalities for numerical stability.
"""
import argparse
import numpy as np
import cvxpy as cp
from terwilliger_lovasz import II, blocks_list, gamma_coef, alpha_coef, binom


def krawtchouk(j, i, n, q):
    s = 0
    for al in range(j + 1):
        s += ((-1) ** al) * (q - 1) ** (j - al) * binom(i, al) * binom(n - i, j - al)
    return s


def solve(n, q, D, K, delta, parity_zero=False, solver='SCS', eps=1e-8, verbose=False):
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
    def gam(key):
        i, j, t, p = key
        return gamma_coef(i, j, t, p, n, q)

    cons = [X((0, 0, 0, 0)) == 1]
    for i in range(n + 1):
        cons.append(X((i, 0, 0, 0)) == X((i, i, i, i)))

    # row sums
    for k in range(n + 1):
        terms = []
        for key in keys:
            if key[0] + key[1] - key[2] - key[3] == k:
                c = gam(key)
                if c != 0:
                    terms.append((c, key))
        rhs_c = (D ** n / K) * gam((k, 0, 0, 0))
        scale = max([abs(c) for c, _ in terms] + [abs(rhs_c)])
        if scale == 0:
            continue
        lhs = sum((c / scale) * X(key) for c, key in terms if not fixed_zero[key])
        cons.append(lhs == (rhs_c / scale) * X((k, 0, 0, 0)))

    # Knill-Laflamme 1<=j<delta
    for j in range(1, delta):
        terms = []
        for i in range(n + 1):
            kk = krawtchouk(j, i, n, q)
            if kk != 0:
                c = K * kk * gam((i, 0, 0, 0)) * D ** (-n)
                terms.append((c, i))
        rhs_c = gam((j, 0, 0, 0))
        scale = max([abs(c) for c, _ in terms] + [abs(rhs_c)])
        if scale == 0:
            continue
        lhs = sum((c / scale) * X((i, 0, 0, 0)) for c, i in terms)
        cons.append(lhs == (rhs_c / scale) * X((j, 0, 0, 0)))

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
            prob.solve(solver='SCS', verbose=verbose, eps=eps, max_iters=300000)
        else:
            prob.solve(solver=solver, verbose=verbose)
    except Exception as e:
        print("solver exception:", type(e).__name__, e)
        return None
    print(f"K-PRIMAL n={n} q={q} D={D} K={K} delta={delta} parity={parity_zero} solver={solver}")
    print(f"  status={prob.status} free={len(free)} blocks={len(blocks)} "
          f"blockdim={sum(b.shape[0] for b in blocks)}")
    if x.value is not None:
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
    ap = argparse.ArgumentParser()
    ap.add_argument('--n', type=int, required=True)
    ap.add_argument('--q', type=int, required=True)
    ap.add_argument('--D', type=int, required=True)
    ap.add_argument('--K', type=int, required=True)
    ap.add_argument('--delta', type=int, required=True)
    ap.add_argument('--parity', type=int, default=0)
    ap.add_argument('--solver', default='SCS')
    ap.add_argument('--eps', type=float, default=1e-8)
    a = ap.parse_args()
    solve(a.n, a.q, a.D, a.K, a.delta, bool(a.parity), solver=a.solver, eps=a.eps)
