"""
3-copy symmetric extension of the level-2 point Gamma_2*:
ansatz  Gamma_3 = sum_f a_f (x)_p Pi_{f(p)},  f:[n]->{T,S,G} (trivial/standard/sign
S_3 irreps), Pi_lambda = central sector projectors on (C^d)^3.  a_f>=0 => PSD.
Pair marginal per party: Tr_3 Pi_T = ((d+2)/3) Pi_Sym, Tr_3 Pi_G = ((d-2)/3) Pi_Lam,
Tr_3 Pi_S = (2(d-1)/3) Pi_Sym + (2(d+1)/3) Pi_Lam.
Pair marginal must equal Gamma_2* = sum_t lambda_t Pi_t (diagonal in Sym/Lam basis,
eigenvalue lambda_t on configurations with t Lam parties).
With S_n symmetry a_f depends only on counts (nT,nS,nG).
Coefficients:
  Coeff_T(S-set of size t) = sum_f a_f prod_{p in S} beta_{f(p)} prod_{p notin S} alpha_{f(p)}
     alpha_T=(d+2)/3, beta_T=0
     alpha_S=2(d-1)/3, beta_S=2(d+1)/3
     alpha_G=0, beta_G=(d-2)/3
Solve LP for a>=0 with Coeff_t = lambda_t, t=0..n-1 (t=n follows from trace? we impose all).
"""
import numpy as np
from fractions import Fraction
from math import comb
from itertools import product

# exact lambda_t for the level-2 solution (recompute)
import sys
sys.path.insert(0, '.')
from exact_level2 import decide, check_point


def get_lambdas(n, d):
    info = decide(n, d, verbose=False)
    x0 = info['x0']
    ok, lam = check_point(n, d, x0)
    assert ok
    return lam, x0


def coeff_matrix(n, d):
    """Return matrix M[t][fcount] where Coeff_t = sum_counts M[t][count]*a_count,
    counts indexed by (nT,nS,nG) with nT+nS+nG=n."""
    alpha = {'T': Fraction(d+2, 3), 'S': Fraction(2*(d-1), 3), 'G': Fraction(0)}
    beta = {'T': Fraction(0), 'S': Fraction(2*(d+1), 3), 'G': Fraction(d-2, 3)}
    types = ['T', 'S', 'G']
    # all count vectors
    counts = [(a, b, n-a-b) for a in range(n+1) for b in range(n+1-a)]
    idx = {c: i for i, c in enumerate(counts)}
    M = [[Fraction(0)]*len(counts) for _ in range(n+1)]
    for ci, (nT, nS, nG) in enumerate(counts):
        # assignments of types to parties with these counts: multinomial n!/(nT!nS!nG!)
        mult = Fraction(comb(n, nT)*comb(n-nT, nS))
        for t in range(n+1):
            # sum over assignments: choose which parties are in S (first t positions)
            # Coeff_t = sum over ways: product over first t of beta, rest alpha
            # We can compute by summing over counts in the first group: iT,iS,iG and rest nT-iT,...
            val = Fraction(0)
            for iT in range(0, min(nT, t)+1):
                for iS in range(0, min(nS, t-iT)+1):
                    iG = t-iT-iS
                    if iG < 0 or iG > nG: continue
                    jT, jS, jG = nT-iT, nS-iS, nG-iG
                    # multinomial splits
                    ways = (Fraction(comb(t, iT))*comb(t-iT, iS)) * (Fraction(comb(n-t, jT))*comb(n-t-jT, jS))
                    val += ways * (beta['T']**iT)*(beta['S']**iS)*(beta['G']**iG)*(alpha['T']**jT)*(alpha['S']**jS)*(alpha['G']**jG)
            M[t][ci] = mult * val
    return M, counts


def solve(n, d):
    from scipy.optimize import linprog
    lam, x0 = get_lambdas(n, d)
    # scale: lambda are tiny; scale target to O(1) by dividing by lam[0]? keep float
    M, counts = coeff_matrix(n, d)
    A = np.array([[float(M[t][i]) for i in range(len(counts))] for t in range(n+1)])
    b = np.array([float(v) for v in lam])
    # scale rows to O(1)
    scale = np.abs(A).max(axis=1)
    scale[scale == 0] = 1
    As = A/scale[:, None]; bs = b/scale
    res = linprog(c=np.zeros(len(counts)), A_eq=As, b_eq=bs,
                  bounds=[(0, None)]*len(counts), method='highs')
    return res, M, counts, lam


if __name__ == "__main__":
    for (n, d) in [(4, 2), (5, 2), (6, 2), (7, 2), (6, 4), (7, 4), (8, 4), (8, 8)]:
        res, M, counts, lam = solve(n, d)
        feas = res.status == 0
        extra = ""
        if feas:
            res2 = np.abs(np.array([[float(M[t][i]) for i in range(len(counts))] for t in range(n+1)]) @ res.x
                          - np.array([float(v) for v in lam]))
            extra = f" max_res={res2.max():.2e}, #positive a={np.sum(res.x>1e-12)}/{len(counts)}"
        print(f"n={n} d={d}: sector-ansatz extension feasible={feas} (lam0={float(lam[0]):.3e}){extra}")
