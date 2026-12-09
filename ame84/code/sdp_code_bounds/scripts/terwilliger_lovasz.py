"""Terwilliger-symmetrised Lovasz SDP for self-dual (K=1) quantum codes.

Reimplementation (from the published formulas, not executing downloaded code) of
  - primal feasibility SDP Eq. (red_lovasz) of Anglès Munné-Nemec-Huber 2408.10323
  - dual SDP Eq. (dual_sol), following the authors' public formulas.

Generalised alphabet size q (q=4 for qubit Pauli labels, q=16 for ququart
Pauli labels) and local Hilbert dimension D (2 or 4).  The commutation zero
x=0 if t-p odd is the qubit anticommutation condition; it can be switched off.
"""
import argparse, math, sys
import numpy as np
import cvxpy as cp


def binom(n, k):
    if k < 0 or k > n or n < 0:
        return 0
    return math.comb(n, k)


def multinomial(n, i, j, k, l):
    if min(i, j, k, l) < 0 or i + j + k + l > n:
        return 0
    return math.factorial(n) // (math.factorial(i) * math.factorial(j)
                                 * math.factorial(k) * math.factorial(l)
                                 * math.factorial(n - i - j - k - l))


def gamma_coef(i, j, t, p, n, q):
    return (q - 1) ** (i + j - t) * (q - 2) ** (t - p) * multinomial(n, p, t - p, i - t, j - t)


def beta_coef(i, j, k, m, t):
    s = 0
    for u in range(m + 1):
        s += ((-1) ** (t - u)) * binom(u, t) * binom(m - 2 * k, m - k - u) \
             * binom(m - k - u, i - u) * binom(m - k - u, j - u)
    return s


def alpha_coef(i, j, t, p, a, k, n, q):
    s = 0
    for g in range(p + 1):
        s += ((-1) ** (a - g)) * binom(a, g) * binom(t - a, p - g) * (q - 2) ** (t - a - p + g)
    expo = (i + j) / 2.0 - t
    return beta_coef(i - a, j - a, k - a, n - a, t - a) * ((q - 1) ** expo) * s


def II(q, n):
    """Index set of Terwilliger variables: 0<=p<=t<=i,j, i+j<=t+n."""
    out = []
    for i in range(n + 1):
        for j in range(n + 1):
            for t in range(max(0, i + j - n), min(i, j) + 1):
                for p in range(t + 1):
                    out.append((i, j, t, p))
    return out


def blocks_list(n):
    return [(a, k) for a in range(n + 1) for k in range(a, (n + a) // 2 + 1)]


def solve_primal(n, q, D, delta, parity_zero, solver='CLARABEL', verbose=True):
    """Feasibility of the symmetry-reduced Lovasz primal.

    x variables indexed by II(q,n).  Zero constraints eliminate many variables.
    Blocks B_{a,k}[i,j] = sum_{t,p} alpha(i,j,t,p,a,k) x[i,j,t,p], PSD.
    """
    idx = {key: m for m, key in enumerate(II(q, n))}
    keys = list(idx.keys())
    pure_zero = lambda i, j, t, p: bool({i, j, i + j - t - p} & set(range(1, delta)))
    # variable is identically zero?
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
    # structure: x[0,0,0,0] = 1 ; x[i,0,0,0] = x[i,i,i,i]
    cons.append(X((0, 0, 0, 0)) == 1)
    for i in range(n + 1):
        cons.append(X((i, 0, 0, 0)) == X((i, i, i, i)))
    # normalization: sum_i gamma(i,0,0,0) x[i,0,0,0] = D^n
    cons.append(sum(gamma_coef(i, 0, 0, 0, n, q) * X((i, 0, 0, 0)) for i in range(n + 1)) == D ** n)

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
                        if key in idx and not fixed_zero[key]:
                            ac = alpha_coef(i, j, t, p, a, k, n, q)
                            if ac != 0:
                                expr = expr + ac * x[fidx[key]]
                B[ii, jj] = expr
        blocks.append(B)
    for B in blocks:
        cons.append(cp.bmat(B) >> 0)

    prob = cp.Problem(cp.Minimize(0), cons)
    try:
        prob.solve(solver=solver, verbose=verbose)
    except Exception as e:
        print("solver exception:", e)
        return None, None
    print(f"PRIMAL n={n} q={q} D={D} delta={delta} parity_zero={parity_zero}")
    print("status:", prob.status, " free vars:", len(free), " blocks:", len(blocks),
          " total dim:", sum(b.shape[0] for b in blocks))
    if x.value is not None:
        xv = np.array(x.value).ravel()
        eq_res = []
        for c in cons:
            if isinstance(c, bool):
                continue
            try:
                v = c.violation()
            except Exception:
                continue
            if v is not None:
                try:
                    eq_res.append(float(np.max(np.abs(np.asarray(v)))))
                except Exception:
                    pass
        print("  max equality residual: %.3e" % (max(eq_res) if eq_res else 0.0))
        mins = []
        for B in blocks:
            M = np.array([[float(v.value) if hasattr(v, 'value') else float(v) for v in row] for row in B])
            mins.append(float(np.linalg.eigvalsh((M + M.T) / 2)[0]))
        print("  min block eigenvalue: %.3e  (worst block %d)" % (min(mins), int(np.argmin(mins))))
    return prob.status, prob.value


def solve_dual_lovasz(n, q, delta, solver='CLARABEL', verbose=True, upperbound=1.0):
    """Dual of the Lovasz SDP (Eq. dual_sol), general q.

    An artificial upper bound obj <= upperbound makes the dual bounded; if the
    resulting optimum is >0, the primal is infeasible (valid certificate).
    """
    idx = {key: m for m, key in enumerate(II(q, n))}
    bl = blocks_list(n)
    blidx = {key: m for m, key in enumerate(bl)}
    Y = [cp.Variable((n + a - 2 * k + 1, n + a - 2 * k + 1), symmetric=True, name=f'Y{a}_{k}')
         for (a, k) in bl]
    w = cp.Variable(name='w')
    cons = [Y[m] >> 0 for m in range(len(Y))]

    # y[i,j,t,p] as linear expressions
    yexpr = {}
    for (i, j, t, p) in II(q, n):
        g = gamma_coef(i, j, t, p, n, q)
        expr = 0.0
        for k in range(min(i, j) + 1):
            for a in range(max(i, j) + k - n, k + 1):
                if a < 0 or (a, k) not in blidx:
                    continue
                ac = alpha_coef(i, j, t, p, a, k, n, q)
                if ac != 0:
                    expr = expr + ac * Y[blidx[(a, k)]][i - k, j - k]
        yexpr[(i, j, t, p)] = expr / g

    # dual constraints from Eq. (dual_sol)
    for (i, j, t, p) in II(q, n):
        if i != 0 and j != 0 and ((t - p) % 2 == 0) and (i + j - t - p) >= delta:
            cons.append(yexpr[(i, j, t, p)] == 0)
    for i in range(delta, n + 1):
        cons.append(2 * yexpr[(i, 0, 0, 0)] + yexpr[(i, i, i, i)] + w == 0)
    obj = (2 ** n - 1) * w - yexpr[(0, 0, 0, 0)]
    cons.append(obj <= upperbound)
    prob = cp.Problem(cp.Maximize(obj), cons)
    try:
        prob.solve(solver=solver, verbose=verbose)
    except Exception as e:
        print("solver exception:", e)
        return None, None
    print(f"DUAL n={n} q={q} delta={delta} status={prob.status} obj={prob.value:.6f}")
    if Y[0].value is not None:
        zero_keys = [(i, j, t, p) for (i, j, t, p) in II(q, n)
                     if i != 0 and j != 0 and ((t - p) % 2 == 0) and (i + j - t - p) >= delta]
        zres = [abs(float(yexpr[k].value)) for k in zero_keys]
        lres = [abs(float((2 * yexpr[(i, 0, 0, 0)] + yexpr[(i, i, i, i)] + w).value))
                for i in range(delta, n + 1)]
        eigs = [float(np.linalg.eigvalsh((Y[m].value + Y[m].value.T) / 2)[0]) for m in range(len(Y))]
        print("  max |y=0| residual: %.3e  max |linear| residual: %.3e  min eigenvalue: %.3e"
              % (max(zres), max(lres), min(eigs)))
    return prob.status, prob.value


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', choices=['primal', 'dual'], default='primal')
    ap.add_argument('--n', type=int, default=7)
    ap.add_argument('--q', type=int, default=4)
    ap.add_argument('--D', type=int, default=2)
    ap.add_argument('--delta', type=int, default=4)
    ap.add_argument('--parity', type=int, default=1)
    ap.add_argument('--solver', default='CLARABEL')
    ap.add_argument('--verbose', type=int, default=1)
    args = ap.parse_args()
    if args.mode == 'primal':
        solve_primal(args.n, args.q, args.D, args.delta, bool(args.parity),
                     solver=args.solver, verbose=bool(args.verbose))
    else:
        solve_dual_lovasz(args.n, args.q, args.delta, solver=args.solver, verbose=bool(args.verbose))
