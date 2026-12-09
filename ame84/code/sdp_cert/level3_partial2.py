"""
Partial level-3 SDP (subset of PSD blocks) for AME(n,d), using matrix variables.

Variables: c_m (S_n-invariant multiset coefficients, 1287 for n=8), and one
symmetric matrix variable M_b per block type (nT,nS,nG), nS<=nSmax.
Constraints:
  - 27 valid linear equations (pair marginal = Gamma_2*, 3-cycle moments; see level3_linear)
  - inversion symmetry m4<->m5 (Hermiticity of the invariant operator)
  - vec(M_b) = sum_m c_m vec(F_b,m)   (sparse linear map)
  - M_b >= 0
Infeasibility of this weaker problem implies infeasibility of the full level-3 SDP.
"""
import numpy as np
import scipy.sparse as sp
import cvxpy as cp
import sys
sys.path.insert(0, '.')
from level3_linear import build as build_linear, monomials

def perms():
    return [(0,1,2),(1,0,2),(2,1,0),(0,2,1),(2,0,1),(1,2,0)]

def sign_of(p):
    inv = sum(1 for i in range(3) for j in range(i+1,3) if p[i] > p[j])
    return (-1)**inv

def std_rep():
    u1 = np.array([1,-1,0])/np.sqrt(2); u2 = np.array([1,1,-2])/np.sqrt(6)
    U = np.column_stack([u1,u2])
    reps = {}
    for i,p in enumerate(perms()):
        P = np.zeros((3,3))
        for a in range(3): P[p[a],a] = 1.0
        reps[i] = U.T @ P @ U
    return reps

def matmul_poly(p, q, n):
    r = {}
    for e1,v1 in p.items():
        for e2,v2 in q.items():
            e = tuple(a+b for a,b in zip(e1,e2))
            if sum(e) <= n:
                prod = np.kron(v1,v2)
                if e in r: r[e] = r[e] + prod
                else: r[e] = prod
    return r

def power(p, m, n):
    r = {tuple([0]*6): np.array([[1.0]])}
    for _ in range(m): r = matmul_poly(r,p,n)
    return r

def block_polys(n, nSmax, d=4):
    reps = std_rep()
    one = lambda j: tuple(1 if i==j else 0 for i in range(6))
    P_T = {one(j): np.array([[1.0]]) for j in range(6)}
    P_G = {one(j): np.array([[float(sign_of(perms()[j]))]]) for j in range(6)}
    P_S = {one(j): reps[j] for j in range(6)}
    out = []
    for nT in range(n+1):
        for nS in range(0, nSmax+1):
            nG = n-nT-nS
            if nG < 0: continue
            poly = matmul_poly(matmul_poly(power(P_T,nT,n), power(P_G,nG,n), n), power(P_S,nS,n), n)
            poly = {m:v for m,v in poly.items() if sum(m)==n}
            out.append(((nT,nS,nG), poly))
    return out

def build_maps(blocks, ms):
    idx = {m:i for i,m in enumerate(ms)}
    N = len(ms)
    out = []
    for key, poly in blocks:
        dim = list(poly.values())[0].shape[0]
        rows, cols, vals = [], [], []
        for m, mat in poly.items():
            j = idx[m]
            for a in range(dim):
                for b in range(dim):
                    if mat[a,b] != 0.0:
                        rows.append(a*dim+b); cols.append(j); vals.append(mat[a,b])
        F = sp.csr_matrix((vals,(rows,cols)), shape=(dim*dim, N))
        out.append((key, dim, F))
    return out

def run(n, d, nSmax, time_limit_s=600, solver='CLARABEL'):
    Aeq, beq, ms = build_linear(n, d)
    N = len(ms); idx = {m:i for i,m in enumerate(ms)}
    blocks = block_polys(n, nSmax, d)
    maps = build_maps(blocks, ms)
    print(f"n={n} d={d} nSmax={nSmax}: vars={N}, lin_eqs={Aeq.shape[0]}, #blocks={len(maps)}, "
          f"block dims={sorted(set(m[1] for m in maps))}, total PSD scalars={sum(m[1]**2 for m in maps)}")
    # substitution c = D^{-3} y  (D=d^n); block matrix M = D^{-3} F y, impose M'=F y >=0.
    # row-equilibrate equations: (Aeq/rmax) y = D^3 beq/rmax
    D3 = d**(3*n)
    rmax = np.abs(Aeq).max(axis=1); rmax[rmax==0]=1.0
    As = Aeq/rmax[:,None]
    bs = D3*beq/rmax
    c = cp.Variable(N)
    cons = [As @ c == bs]
    for m in ms:
        mi = (m[0],m[1],m[2],m[3],m[5],m[4])
        if m < mi:
            cons.append(c[idx[m]] == c[idx[mi]])
    vars_ = [c]
    for key, dim, F in maps:
        M = cp.Variable((dim,dim), symmetric=True)
        cons.append(M >> 0)
        cons.append(cp.vec(M, order='C') == F @ c)
        vars_.append(M)
    prob = cp.Problem(cp.Minimize(0), cons)
    try:
        prob.solve(solver=getattr(cp, solver), verbose=False)
    except Exception as e:
        print("solver error:", str(e)[:300]); return None
    print("  status:", prob.status)
    return prob.status

if __name__ == "__main__":
    nSmax = int(sys.argv[1]) if len(sys.argv)>1 else 2
    run(8, 4, nSmax)
