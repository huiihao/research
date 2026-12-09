"""Diagnostics on the 34/35 near-AME(8,4) state.

Questions:
 (1) exact numerical rank of the failing flattening; singular value profile;
 (2) structure of the dominant rank-64 left support P (operator entanglement);
 (3) can 4 local-unitary images of the near-solution have row supports
     spanning C^256 at the failing cut?  (necessary condition for a
     k-branch repair of the rank-deficient marginal).
"""
import numpy as np
from itertools import combinations

np.set_printoptions(precision=6, suppress=True)

# ---------- states ----------
mul = [[0,0,0,0],[0,1,2,3],[0,2,3,1],[0,3,1,2]]

def ame44():
    psi = np.zeros((4,)*4, dtype=complex)
    for x in range(4):
        for y in range(4):
            psi[x, y, x ^ y, x ^ mul[2][y]] = 0.25
    return psi

def build_near_npz(path=r'D:/lefttosolve/paper/ancillary/near_solution_gates.npz'):
    d = np.load(path)
    U = d['gates']
    pairs = d['party_pairs']
    psi4 = ame44()
    psi8 = np.kron(psi4.reshape(-1), psi4.reshape(-1)).reshape((4,)*8)
    perm = (0,4,1,5,2,6,3,7)
    inv = tuple(np.argsort(perm))
    T = psi8.transpose(perm).reshape(16,16,16,16)
    for ax in range(4):
        T = np.moveaxis(T, ax, 0)
        T = U[ax] @ T.reshape(16,-1)
        T = T.reshape((16,)*4)
        T = np.moveaxis(T, 0, ax)
    return T.reshape((4,)*8).transpose(inv)

def build_jiyong():
    G = [[0,0,1,0,1,2,2,1],[0,0,2,2,1,1,1,0],[1,2,0,3,2,0,1,3],[0,2,3,0,1,0,3,1],
         [1,1,2,1,0,1,0,2],[2,1,0,0,1,0,3,1],[2,1,1,3,0,3,0,0],[1,0,3,1,2,1,0,0]]
    def tr4(x): return 1 if x in (2,3) else 0
    X = np.array(list(__import__('itertools').product(range(4), repeat=8)), dtype=np.int64)
    psi = np.zeros(65536, dtype=complex)
    for idx, x in enumerate(X):
        q = 0
        for i in range(8):
            for j in range(i+1,8):
                q ^= mul[G[i][j]][mul[x[i]][x[j]]]
        psi[idx] = (-1.0)**tr4(q)/256.0
    return psi.reshape((4,)*8)

subs = []
for S in combinations(range(8),4):
    if tuple(sorted(set(range(8)) - set(S))) not in subs:
        subs.append(S)

def flat(T, S):
    comp = [k for k in range(8) if k not in S]
    return T.transpose(list(S)+comp).reshape(256,256)

def report(name, T):
    devs = []
    for S in subs:
        M = flat(T, S)
        rho = M @ M.conj().T
        devs.append((float(np.linalg.norm(rho - np.eye(256)/256)**2), S))
    devs.sort(reverse=True)
    print(f'== {name}: worst cuts')
    for v, S in devs[:3]:
        print(f'   {S}: {v:.6e}  ({v*256:.4f}/256)')
    S = devs[0][1]
    M = flat(T, S)
    sv = np.linalg.svd(M, compute_uv=False)
    print(f'   failing cut {S}: sv[0]={sv[0]:.12f} sv[63]={sv[63]:.12f} sv[64]={sv[64]:.3e}')
    for thr in [1e-6,1e-8,1e-10,1e-12,1e-14]:
        print(f'     rank(sv>{thr:.0e}) = {int((sv>thr).sum())}')
    print(f'     rank(sv>1e-12*max) = {int((sv>1e-12*sv[0]).sum())}')
    print(f'     sv[60:70] = {sv[60:70]}')
    print(f'     tail summary: {np.sum(sv[64:]**2):.3e} (sum of squared tail sv)')
    rho = M @ M.conj().T
    ev = np.linalg.eigvalsh(rho)
    print(f'     rho eigenvalues: top {ev[-1]:.6e}, 64th-from-top {ev[-64]:.6e}, max tail {ev[-65]:.3e}')
    # left support of dominant block
    Usvd, s, Vh = np.linalg.svd(M)
    P = Usvd[:, :64] @ Usvd[:, :64].conj().T
    trP = np.trace(P).real
    print(f'     tr(P_dom) = {trP:.9f}, ||P M M^dag - P/64|| = {np.linalg.norm(P@(M@M.conj().T) - P/64):.3e}')
    # operator entanglement of P across bipartitions of the four parties S.
    # P is an operator on H_S = (C^4)^4 with 8 tensor indices (4 row + 4 col),
    # row parties in S order then col parties in S order.
    P8 = P.reshape((4,)*8)
    Sl = list(S)
    for part in [((0,2),(3,5)), ((0,3),(2,5)), ((0,5),(2,3)), ((0,),(2,3,5))]:
        A, B = part
        rA = [Sl.index(p) for p in A]
        rB = [Sl.index(p) for p in B]
        axes = rA + [4+i for i in rA] + rB + [4+i for i in rB]
        Q = P8.transpose(*axes).reshape(4**len(A)*4**len(A), 4**len(B)*4**len(B))
        sch = np.linalg.svd(Q, compute_uv=False)
        p = sch**2
        p = p[p > 1e-16]
        ent = -np.sum(p*np.log(p))
        print(f'     op-Schmidt P across {A}|{B}: entropy={ent:.4f} rank={len(p)} top weights {p[:4]}')
    # factorisation test: is P a product of on-site projectors?
    # check P = P0 (x) P2 (x) P3 (x) P5 with P_p = 4x4?  rank would then be a product.
    return S, M, Usvd, sv

if __name__ == '__main__':
    Tn = build_near_npz()
    print('norm', np.linalg.norm(Tn))
    S, M, Udom, sv = report('near (npz gates)', Tn)
    # also via ame_fullopt build_near for cross-check
    import sys
    sys.path.insert(0, r'D:/lefttosolve/oma-research')
    import ame_fullopt as A
    Tn2 = A.build_near()
    print('cross-check ||npz - npy|| =', np.linalg.norm(Tn.reshape(-1)-Tn2.reshape(-1)))
    report('near (npy gates)', Tn2)

    try:
        Sj = build_jiyong()
        report('sparse1024', Sj)
    except Exception as e:
        print('jiyong build failed', e)
        Sj = np.load(r'D:/lefttosolve/oma-research/sparse1024.npy').reshape((4,)*8)
        report('sparse1024 (npy)', Sj)
