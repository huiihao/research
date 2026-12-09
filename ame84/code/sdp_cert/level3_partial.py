"""
Partial level-3 SDP for AME(n,d): subset of PSD blocks.
Variables: c_m, S_n-invariant coefficients, m=(m0..m5) sum n (1287 for n=8).
For a Hermitian invariant Gamma_3, c_m = c_{inv(m)} (involution swaps the two
3-cycles: m4<->m5); imposed as linear equalities.
Linear constraints: the 27 level-3 equations (pair marginal = Gamma_2*, 3-cycle
moments both orientations), from level3_linear.py.
PSD: blocks M_(nT,nS,nG) = sum_m c_m [x^m] P_T^nT P_G^nG P_std^nS  >= 0,
     for all block types with nS <= nSmax (a true subset of the 45 required blocks).
Infeasible => full level-3 SDP infeasible.
"""
import numpy as np
import cvxpy as cp
from math import comb
import sys
sys.path.insert(0, '.')
from level3_linear import build as build_linear, monomials

def perms():
    return [(0,1,2),(1,0,2),(2,1,0),(0,2,1),(2,0,1),(1,2,0)]

def std_rep(d=4):
    # standard 2-dim irrep of S_3: restriction of permutation matrices to sum=0
    u1 = np.array([1,-1,0])/np.sqrt(2)
    u2 = np.array([1,1,-2])/np.sqrt(6)
    U = np.column_stack([u1,u2])
    reps = {}
    for i,p in enumerate(perms()):
        P = np.zeros((3,3))
        for a in range(3):
            P[p[a], a] = 1.0   # permutation matrix
        reps[i] = U.T @ P @ U
    return reps

def sign_of(p):
    # parity of permutation tuple
    inv = 0
    for i in range(len(p)):
        for j in range(i+1,len(p)):
            if p[i] > p[j]: inv += 1
    return (-1)**inv

def poly_mul_matrix(p, q, deg_max):
    """p,q dicts exponent->matrix (numpy). Returns truncated product."""
    r = {}
    for e1, v1 in p.items():
        for e2, v2 in q.items():
            e = tuple(a+b for a,b in zip(e1,e2))
            if sum(e) <= deg_max:
                if e not in r:
                    r[e] = np.zeros_like(v1) if v1.shape==v2.shape else None
                    r[e] = np.kron(v1, v2) if False else r[e]
                # matrix multiplication of the coefficient matrices (they act on same space)
                r[e] = r.get(e, 0) + v1 @ v2
    return r

def block_polys(n, nSmax, d=4):
    """Return list of (nT,nS,nG) and dict monomial->matrix for each."""
    reps = std_rep(d)
    mon = monomials(n)
    # base polynomials: P_T scalar, P_G scalar, P_std 2x2
    P_T = {tuple(1 if i==j else 0 for i in range(6)): np.array([[1.0]]) for j in range(6)}
    P_G = {tuple(1 if i==j else 0 for i in range(6)): np.array([[float(sign_of(perms()[j]))]]) for j in range(6)}
    P_S = {tuple(1 if i==j else 0 for i in range(6)): reps[j] for j in range(6)}
    def mul(p,q):
        r={}
        for e1,v1 in p.items():
            for e2,v2 in q.items():
                e=tuple(a+b for a,b in zip(e1,e2))
                if sum(e)<=n:
                    r[e]=r.get(e,np.zeros((v1.shape[0]*v2.shape[0]//1,)) if False else None)
        return r
    def matmul(p,q):
        r={}
        for e1,v1 in p.items():
            for e2,v2 in q.items():
                e=tuple(a+b for a,b in zip(e1,e2))
                if sum(e)<=n:
                    prod = np.kron(v1, v2)
                    r[e] = r.get(e, 0) + prod
        return r
    def power(p, m):
        r = {tuple([0]*6): np.array([[1.0]])}
        for _ in range(m): r = matmul(r, p)
        return r
    out = []
    for nT in range(n+1):
        for nS in range(0, nSmax+1):
            nG = n - nT - nS
            if nG < 0: continue
            poly = matmul(matmul(power(P_T,nT), power(P_G,nG)), power(P_S,nS))
            # keep degree-n monomials only
            poly = {m:v for m,v in poly.items() if sum(m)==n}
            out.append(((nT,nS,nG), poly))
    return out

if __name__ == "__main__":
    n, d = 8, 4
    Aeq, beq, ms = build_linear(n, d)
    idx = {m:i for i,m in enumerate(ms)}
    N = len(ms)
    print(f"vars={N}, linear eqs={Aeq.shape[0]}")
    nSmax = int(sys.argv[1]) if len(sys.argv)>1 else 2
    blocks = block_polys(n, nSmax, d)
    print(f"blocks with nS<={nSmax}: {len(blocks)}, sizes {sorted(set(b[1][list(b[1].keys())[0]].shape[0] for b in blocks))}")
    c = cp.Variable(N)
    cons = [Aeq @ c == beq]
    # inversion symmetry m4 <-> m5
    inv = {}
    for m in ms:
        mi = (m[0],m[1],m[2],m[3],m[5],m[4])
        inv[m] = mi
    sym_cons = []
    for m in ms:
        if m < inv[m]:
            sym_cons.append(c[idx[m]] == c[idx[inv[m]]])
    cons += sym_cons
    print(f"symmetry eqs={len(sym_cons)}")
    for (key, poly) in blocks:
        dim = poly[list(poly.keys())[0]].shape[0]
        M = cp.zeros((dim,dim))
        for m, mat in poly.items():
            if m in idx:
                M = M + c[idx[m]] * mat
        cons.append(M >> 0)
    prob = cp.Problem(cp.Minimize(0), cons)
    print("solving...")
    try:
        prob.solve(solver=cp.CLARABEL, verbose=False)
        print("status:", prob.status)
    except Exception as e:
        print("solver error:", str(e)[:300])
