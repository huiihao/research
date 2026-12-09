"""Symmetry-reduced Lovasz primal in the well-scaled variables z = gamma * x.

z[i,j,t,p] = gamma(i,j,t,p) x[i,j,t,p] are the natural moment (lambda) variables.

Constraints (K=1, pure, general q, local dimension D):
  z[0,0,0,0]=1
  z[i,0,0,0]=z[i,i,i,i]                     (gamma factors agree)
  z=0 on pure-code zero set; optionally t-p odd (qubit commutation zeros)
  row sums  : sum_{i+j-t-p=k} z[i,j,t,p] = D^n z[k,0,0,0]
  KL/MacW  : D^{-n} sum_i K_j(i;n,q) z[i,0,0,0] = z[j,0,0,0]  (0<=j<delta)
  blocks   : ( sum_{t,p} (alpha/gamma)(i,j,t,p,a,k) z[i,j,t,p] ) PSD.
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


def solve_z(n, q, D, delta, parity_zero, solver='SCS', verbose=False, eps=1e-8):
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
    z = cp.Variable(len(free), name='z')
    def Z(key):
        return 0.0 if fixed_zero[key] else z[fidx[key]]
    def gam(key):
        i, j, t, p = key
        return gamma_coef(i, j, t, p, n, q)

    cons = [Z((0, 0, 0, 0)) == 1]
    for i in range(n + 1):
        cons.append(Z((i, 0, 0, 0)) == Z((i, i, i, i)))
    for k in range(n + 1):
        lhs = 0.0
        for key in keys:
            if key[0] + key[1] - key[2] - key[3] == k and not fixed_zero[key]:
                lhs = lhs + z[fidx[key]]
        cons.append(lhs == (D ** n) * Z((k, 0, 0, 0)))
    for j in range(delta):
        lhs = 0.0
        for i in range(n + 1):
            kk = krawtchouk(j, i, n, q)
            if kk != 0:
                lhs = lhs + kk * Z((i, 0, 0, 0))
        cons.append(lhs * D ** (-n) == Z((j, 0, 0, 0)))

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
                            ac = alpha_coef(i, j, t, p, a, k, n, q) / gam(key)
                            if ac != 0:
                                expr = expr + ac * z[fidx[key]]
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
    print(f"Z-PRIMAL n={n} q={q} D={D} delta={delta} parity_zero={parity_zero} solver={solver}")
    print(f"  status={prob.status} free={len(free)} blocks={len(blocks)} "
          f"blockdim={sum(b.shape[0] for b in blocks)}")
    if z.value is not None:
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
        # scale of z
        zval = np.array(z.value).ravel()
        print("  |z| range: %.2e .. %.2e" % (np.min(np.abs(zval)), np.max(np.abs(zval))))
    return prob.status


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--n', type=int, required=True)
    ap.add_argument('--q', type=int, required=True)
    ap.add_argument('--D', type=int, required=True)
    ap.add_argument('--delta', type=int, required=True)
    ap.add_argument('--parity', type=int, default=0)
    ap.add_argument('--solver', default='SCS')
    ap.add_argument('--eps', type=float, default=1e-8)
    a = ap.parse_args()
    solve_z(a.n, a.q, a.D, a.delta, bool(a.parity), solver=a.solver, eps=a.eps)
