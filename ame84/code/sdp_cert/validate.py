"""
Validation of (i) the swap-purity identity Tr(F_S |psi><psi|^x2) = Tr(rho_S^2),
(ii) the commutant marginal coefficient formula C(a,b,i,j), by brute force.
"""
import numpy as np
from itertools import combinations
from math import comb

def rand_state(n, d, rng):
    psi = rng.normal(size=d**n) + 1j*rng.normal(size=d**n)
    return psi/np.linalg.norm(psi)

def partial_reduce_keep(psi, n, d, keep):  # keep: set of parties (copy A)
    # returns rho on kept parties
    T = np.reshape(psi, [d]*n)
    tr = [i for i in range(n) if i not in keep]
    T2 = np.transpose(T, keep + tr)
    k = len(keep)
    M = T2.reshape(d**k, -1)
    return M @ M.conj().T

def F_perm(n, d, perm):
    """permutation operator on (C^d)^n given perm as list of images"""
    # build by acting on basis: too slow for big; use tensor structure via index mapping
    D = d**n
    F = np.zeros((D, D), dtype=complex)
    for idx in range(D):
        x = np.unravel_index(idx, [d]*n)
        y = tuple(x[perm[p]] for p in range(n))
        j = np.ravel_multi_index(y, [d]*n)
        F[j, idx] = 1.0
    return F

def check_purity_identity():
    rng = np.random.default_rng(0)
    n, d = 3, 2
    psi = rand_state(n, d, rng)
    # Gamma = psi psi^dag (x) psi psi^dag ; F_S swaps copy A party p with copy B party p
    # Build Gamma as D^2 x D^2 matrix
    D = d**n
    rho = np.outer(psi, psi.conj())
    G = np.kron(rho, rho)
    # F_S: permutation of 2n factors: (A0 B0 A1 B1 ...) swap A_p,B_p for p in S
    for S in [set(), {0}, {0,1}, {0,1,2}]:
        perm = []
        # factor order: A0..A(n-1), B0..B(n-1)
        for p in range(n):
            if p in S:
                perm.append(n+p)
            else:
                perm.append(p)
        for p in range(n):
            if p in S:
                perm.append(p)
            else:
                perm.append(n+p)
        # perm maps new-factor-index? our F_perm: F[y,x]=1 with y_p = x[perm[p]]
        F = F_perm(2*n, d, perm)
        val = np.trace(F @ G)
        rhoS = partial_reduce_keep(psi, n, d, sorted(S))
        target = np.trace(rhoS @ rhoS)
        print(f"  S={sorted(S)}: Tr(F_S Gamma)={val.real:.12f}  Tr(rho_S^2)={target.real:.12f}  diff={abs(val-target):.2e}")

def check_marginal_formula():
    rng = np.random.default_rng(1)
    for (n, d) in [(2,2),(3,2),(3,3),(4,2)]:
        print(f" -- n={n} d={d}")
        D = d**n
        # random real c_S
        subsets = []
        for k in range(n+1):
            for S in combinations(range(n), k):
                subsets.append(set(S))
        c = {tuple(sorted(S)): rng.normal() for S in subsets}
        c[()] = 1.3
        # build Gamma
        G = sum(c[tuple(sorted(S))] * F_perm(n, d, [ (n+p if p in S else p) if p in S else p for p in range(n)] ) if False else 0 for S in subsets)
        # F_S on H (x) H: swap copy A party p with copy B party p for p in S
        G = np.zeros((D*D, D*D), dtype=complex)
        for S in subsets:
            perm = []
            for p in range(n):
                perm.append(n+p if p in S else p)
            for p in range(n):
                perm.append(p if p in S else n+p)
            G += c[tuple(sorted(S))] * F_perm(2*n, d, perm)
        K = n//2
        ok = True
        for a in range(K+1):
            for b in range(K+1):
                for T1 in combinations(range(n), a):
                    for T2 in combinations(range(n), b):
                        # marginal: keep copy-A T1 and copy-B T2; trace out rest of A and B
                        keep = list(T1) + [n+t for t in T2]
                        # brute force partial trace of G
                        A = np.reshape(G, [d]*(2*n) + [d]*(2*n))  # G as operator: row indices 2n, col 2n
                        # partial trace over row=col traced parties
                        traced = [p for p in range(2*n) if p not in keep]
                        M = np.trace(A, axis1=traced[0], axis2=2*n+traced[0]) if False else None
                        # simpler: use reshape on rows and cols
                        # permute factors so kept first
                        allp = list(range(2*n))
                        order = keep + [p for p in allp if p not in keep]
                        B = np.transpose(A, order + [2*n+j for j in order])
                        kk = len(keep)
                        tr = 2*n - kk
                        # trace out last tr row-indices with last tr col-indices
                        C = B
                        for _ in range(tr):
                            C = np.trace(C, axis1=2*n-1, axis2=4*n-1)
                        M = C.reshape(d**kk, d**kk)
                        # formula
                        i = len(set(T1) & set(T2))
                        r = n - a - b + i
                        for j in range(0, i+1):
                            CU = 0.0
                            for m1 in range(0, a-i+1):
                                for m2 in range(0, b-i+1):
                                    for m4 in range(0, r+1):
                                        m = j+m1+m2+m4
                                        cS = c[tuple(sorted(list(range(m)) if False else []))] if False else None
                            # use symmetry c depending on size? here c is arbitrary, so formula not applicable
        # skip arbitrary-c check; instead test with c depending only on size
    print("  (marginal-formula check with size-only c follows)")

def check_marginal_formula_sizeonly():
    rng = np.random.default_rng(2)
    for (n, d) in [(2,2),(3,2),(3,3),(4,2)]:
        D = d**n
        K = n//2
        ck = [rng.normal() for _ in range(n+1)]
        subsets = [set(S) for k in range(n+1) for S in combinations(range(n), k)]
        G = np.zeros((D*D, D*D), dtype=complex)
        Fs = {}
        for S in subsets:
            perm = []
            for p in range(n):
                perm.append(n+p if p in S else p)
            for p in range(n):
                perm.append(p if p in S else n+p)
            Fs[tuple(sorted(S))] = F_perm(2*n, d, perm)
            G += ck[len(S)] * Fs[tuple(sorted(S))]
        maxerr = 0.0
        for a in range(K+1):
            for b in range(K+1):
                for T1 in combinations(range(n), a):
                    for T2 in combinations(range(n), b):
                        keep = list(T1) + [n+t for t in T2]
                        A = np.reshape(G, [d]*(2*n) + [d]*(2*n))
                        allp = list(range(2*n))
                        order = keep + [p for p in allp if p not in keep]
                        B = np.transpose(A, order + [2*n+j for j in order])
                        kk = len(keep); tr = 2*n - kk
                        C = B
                        for _ in range(tr):
                            C = np.trace(C, axis1=2*n-1, axis2=4*n-1)
                        M = C.reshape(d**kk, d**kk)
                        i = len(set(T1) & set(T2)); r = n - a - b + i
                        Mf = np.zeros_like(M)
                        for j in range(0, i+1):
                            CU = d**(a+b-2*i+2*r) * sum(
                                ck[j+m1+m2+m4]*comb(a-i,m1)*comb(b-i,m2)*comb(r,m4)*d**(-(m1+m2+m4))
                                for m1 in range(a-i+1) for m2 in range(b-i+1) for m4 in range(r+1))
                            # basis operator: F_p on each p in U (|U|=j) tensor I elsewhere
                            # build for all U of size j: sum over U
                            from itertools import combinations as combs
                            for U in combs(T1 and sorted(set(T1)&set(T2)), j) if False else []:
                                pass
                            # construct single basis element for a canonical U of size j
                            if j == 0:
                                op = np.eye(d**kk)
                            else:
                                U = tuple(sorted(set(T1)&set(T2))[:j])
                                # F on party p within the kept ordering
                                perm = []
                                # operator on the kept-party space (kk parties, each C^d)
                                factors = []
                                for idx, p in enumerate(keep):
                                    if p in U:
                                        factors.append('F')
                                    elif p in T1:
                                        factors.append('I')
                                    else:
                                        factors.append('I')
                                # build tensor product
                                op = np.array([[1.0]])
                                for f in factors:
                                    if f == 'F':
                                        Fd = np.zeros((d*d,d*d))
                                        for x in range(d):
                                            for y in range(d):
                                                Fd[x*d+y, y*d+x] = 1
                                        op = np.kron(op, Fd)
                                    else:
                                        op = np.kron(op, np.eye(d))
                            Mf += CU * op
                        err = np.abs(M - Mf).max()
                        maxerr = max(maxerr, err)
        print(f"  n={n} d={d}: max |M_brute - M_formula| = {maxerr:.2e}")

if __name__ == "__main__":
    print("purity identity check:")
    check_purity_identity()
    print("marginal formula check (size-only c):")
    check_marginal_formula_sizeonly()
