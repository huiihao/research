"""n=2 embedding construction and strong eigenvalue-multiset test.

Local: A_1 = Comm_Sp(C^16) = M_3 + M_2 + C^3.
  - M_3 block: restriction of L_t to the Sp-invariant subspace (dim 3).
  - M_2 block: 2x2 matrices via the regular-representation matrix-unit method.
  - C^3: three scalar components lambda_i(L_t).
Global n=2: for each orbital multiset {t,u} the operator is
  E_{tu} = L_t (x) L_u + L_u (x) L_t (t != u),  L_t (x) L_t (t == u).
Blocks (17): Sym^2/Lambda^2(M_3), Sym^2/Lambda^2(M_2), M_3(x)M_2,
  M_3(x)s_i, M_2(x)s_i, s_i(x)s_i, s_i(x)s_j.
Strong test: same random M0 from the 256x256 orbital matrices and from the
block construction must have the same eigenvalue multiset, each block
eigenvalue repeated dim_rho times.
"""
import numpy as np, itertools
from collections import defaultdict, Counter


def det(A):
    return (A[0][0] * A[1][1] - A[0][1] * A[1][0]) % 4


def mm(A, B):
    return tuple(tuple(sum(A[i][k] * B[k][j] for k in range(2)) % 4
                       for j in range(2)) for i in range(2))


J = ((0, 1), (3, 0))


def is_sp(A):
    AT = tuple(zip(*A))
    return mm(mm(AT, J), A) == tuple(tuple(x % 4 for x in r) for r in J)


labels = [(a, b) for a in range(4) for b in range(4)]
li = {l: i for i, l in enumerate(labels)}
Sp = []
for a, b, c, d in itertools.product(range(4), repeat=4):
    A = ((a, b), (c, d))
    if det(A) % 2 == 1 and is_sp(A):
        Sp.append(A)


def act(A, v):
    return ((A[0][0] * v[0] + A[0][1] * v[1]) % 4,
            (A[1][0] * v[0] + A[1][1] * v[1]) % 4)


Pmat = []
for A in Sp:
    M = np.zeros((16, 16))
    for ia, lab in enumerate(labels):
        M[li[act(A, lab)], ia] = 1.0
    Pmat.append(M)

# local pair orbits
seen = set()
lorbits = []
for a in labels:
    for b in labels:
        if (a, b) in seen:
            continue
        o = set((act(S, a), act(S, b)) for S in Sp)
        seen |= o
        lorbits.append(sorted(o))
ltype = {}
for t, o in enumerate(lorbits):
    for p in o:
        ltype[p] = t
L = []
for o in lorbits:
    M = np.zeros((16, 16))
    for (a, b) in o:
        M[li[a], li[b]] += 1.0
    L.append(M)
L = np.array(L)
B = np.array([l.ravel() for l in L])
Bt_pinv = np.linalg.pinv(B.T)

# structure constants
Cst = np.zeros((16, 16, 16))
for t in range(16):
    for u in range(16):
        Cst[t, u] = Bt_pinv @ (L[t] @ L[u]).ravel()


def mul(u, v):
    return np.einsum('a,b,abk->k', u, v, Cst)


print('closure residual:',
      max(np.linalg.norm(B.T @ Cst[t, u] - (L[t] @ L[u]).ravel())
          for t in range(16) for u in range(16)))

# center and central idempotents
cols = []
for t in range(16):
    col = []
    for u in range(16):
        col.append((L[t] @ L[u] - L[u] @ L[t]).ravel())
    cols.append(np.concatenate(col))
Mc = np.array(cols).T
Uc, Sc, Vhc = np.linalg.svd(Mc)
rank = int(np.sum(Sc > 1e-9))
Zb = Vhc[rank:].conj().T
mZ = Zb.shape[1]
Zmat = [sum(Zb[t, k] * L[t] for t in range(16)) for k in range(mZ)]
Cz = np.zeros((mZ, mZ, mZ))
for i in range(mZ):
    for j in range(mZ):
        full = Bt_pinv @ (Zmat[i] @ Zmat[j]).ravel()
        Cz[i, j] = Zb.conj().T @ full
e_id = Zb.conj().T @ (Bt_pinv @ np.eye(16).ravel())
rng = np.random.default_rng(0)
z = rng.standard_normal(mZ)
Lz = np.einsum('k,kji->ij', z, Cz)
w, Vv = np.linalg.eig(Lz)
E = []
for q in range(mZ):
    P = np.eye(mZ, dtype=complex)
    for r in range(mZ):
        if r == q:
            continue
        P = P @ (Lz - w[r] * np.eye(mZ)) / (w[q] - w[r])
    eq = P @ e_id
    full = Zb @ eq
    E.append(sum(full[t] * L[t] for t in range(16)))

comp_info = []
for q in range(mZ):
    mats = [E[q] @ L[t] @ E[q] for t in range(16)]
    coords = np.array([Bt_pinv @ M.ravel() for M in mats]).T
    dim = np.linalg.matrix_rank(coords)
    comp_info.append((q, dim, E[q]))
print('components (dim, trace):',
      [(d, round(float(np.trace(E[q]).real), 6)) for q, d, Eq in comp_info])
idx_M3 = [q for q, d, Eq in comp_info if d == 9][0]
idx_M2 = [q for q, d, Eq in comp_info if d == 4][0]
idx_s = [q for q, d, Eq in comp_info if d == 1]
print('M3 id', idx_M3, ' M2 id', idx_M2, ' scalar ids', idx_s)

# ---------------- local block coordinates ----------------
Ptriv = sum(Pmat) / len(Pmat)
U, S, Vh = np.linalg.svd(Ptriv)
Q = U[:, :3]
B3 = np.array([Q.T @ L[t] @ Q for t in range(16)])
cI = Bt_pinv @ np.eye(16).ravel()
print('I16 reconstruction:', np.linalg.norm(sum(cI[t] * L[t] for t in range(16)) - np.eye(16)))
B3I = sum(cI[t] * B3[t] for t in range(16))
print('B3(I)=I3?', np.linalg.norm(B3I - np.eye(3)))


def component_blocks(e, n):
    coords = []
    for t in range(16):
        coords.append(Bt_pinv @ (e @ L[t] @ e).ravel())
    coords = np.array(coords).T
    U_, S_, Vh_ = np.linalg.svd(coords)
    assert int(np.sum(S_ > 1e-6)) == n * n
    Bb = U_[:, :n * n]
    m = np.zeros((n * n, n * n, n * n), dtype=complex)
    for i in range(n * n):
        for j in range(n * n):
            p = mul(Bb[:, i], Bb[:, j])
            m[i, j] = Bb.conj().T @ p
    beta = Bb.conj().T @ (Bt_pinv @ e.ravel())
    r = np.random.default_rng(1).standard_normal(n * n)
    LX = np.einsum('j,jik->ki', r, m)
    w_, Vv_ = np.linalg.eig(LX)
    keys = np.round(np.stack([w_.real, w_.imag], axis=1), 10)
    uq, inv = np.unique(keys, axis=0, return_inverse=True)
    fs = []
    for q in range(len(uq)):
        lam = uq[q, 0] + 1j * uq[q, 1]
        P = np.eye(n * n, dtype=complex)
        for rr in range(len(uq)):
            mu = uq[rr, 0] + 1j * uq[rr, 1]
            if rr == q:
                continue
            P = P @ (LX - mu * np.eye(n * n)) / (lam - mu)
        fs.append(P @ beta)
    f = fs[0]
    f16 = Bb @ f
    ideal = np.array([Bb.conj().T @ mul(Bb[:, i], f16) for i in range(n * n)]).T
    U2, S2, Vh2 = np.linalg.svd(ideal)
    print('DEBUG ideal sv (n=%d):'%n, np.round(S2,8))
    assert int(np.sum(S2 > 1e-6)) == n
    W = U2[:, :n]
    Minv = np.linalg.pinv(W)
    Mi = np.zeros((n * n, n, n), dtype=complex)
    for i in range(n * n):
        Mi[i] = Minv @ m[i].T @ W
    Bt = np.zeros((16, n, n), dtype=complex)
    for t in range(16):
        alpha = Bb.conj().T @ (Bt_pinv @ (e @ L[t] @ e).ravel())
        Bt[t] = np.einsum('i,ijk->jk', alpha, Mi)
    Be = np.einsum('i,ijk->jk', beta, Mi)
    err_id = np.linalg.norm(Be - np.eye(n))
    err_hom = 0.0
    for t in range(16):
        for u in range(16):
            cu = Bt_pinv @ (e @ L[t] @ L[u] @ e).ravel()
            alpha = Bb.conj().T @ cu
            Bl = np.einsum('i,ijk->jk', alpha, Mi)
            err_hom = max(err_hom, np.linalg.norm(Bt[t] @ Bt[u] - Bl))
    return Bt, err_id, err_hom


BtM3, err3, hom3 = component_blocks(E[idx_M3], 3)
BtM2, err2, hom2 = component_blocks(E[idx_M2], 2)
print('M3 regular-rep block checks: B(e)-I=%.2e hom=%.2e' % (err3, hom3))
print('M2 regular-rep block checks: B(e)-I=%.2e hom=%.2e' % (err2, hom2))
print('M3 block eigenvalue check (invariant vs regular):')
for t in range(3):
    print('  t', t, np.round(np.linalg.eigvals(B3[t]), 6),
          np.round(np.linalg.eigvals(BtM3[t]), 6))

lam = np.zeros((16, 3), dtype=complex)
for k, q in enumerate(idx_s):
    eq = E[q]
    for t in range(16):
        lam[t, k] = np.trace(eq @ L[t]) / np.trace(eq)
    err = max(np.linalg.norm(eq @ L[t] @ eq - lam[t, k] * eq) for t in range(16))
    print('scalar component', k, 'err=%.2e' % err)

# ---------------- n=2 orbital matrices ----------------
X = [tuple(int(v) for v in A) for A in itertools.product(range(4), repeat=4)]
groups = defaultdict(list)
for ia, A in enumerate(X):
    for ib, Bb_ in enumerate(X):
        tt = [ltype[((A[2 * s], A[2 * s + 1]), (Bb_[2 * s], Bb_[2 * s + 1]))]
              for s in range(2)]
        groups[tuple(sorted(tt))].append((ia, ib))
keys = sorted(groups.keys())
O = len(keys)
print('n=2 orbitals:', O)
Eorb = np.zeros((O, 256, 256))
for oi, k in enumerate(keys):
    for (ia, ib) in groups[k]:
        Eorb[oi, ia, ib] = 1.0


# ---------------- block assembly ----------------
def sym2_op(x, y):
    d = x.shape[0]
    basis = [(i, j) for i in range(d) for j in range(i, d)]
    M = np.zeros((len(basis), len(basis)), dtype=complex)
    for ci, (i, j) in enumerate(basis):
        ei = np.zeros(d); ei[i] = 1
        ej = np.zeros(d); ej[j] = 1
        if i == j:
            out = 0.5 * (np.outer(x @ ei, y @ ei) + np.outer(y @ ei, x @ ei))
        else:
            out = 0.5 * (np.outer(x @ ei, y @ ej) + np.outer(x @ ej, y @ ei)
                         + np.outer(y @ ei, x @ ej) + np.outer(y @ ej, x @ ei))
        for c2, (k, l) in enumerate(basis):
            M[c2, ci] = out[k, l]
    return M


def alt2_op(x, y):
    d = x.shape[0]
    basis = [(i, j) for i in range(d) for j in range(i + 1, d)]
    M = np.zeros((len(basis), len(basis)), dtype=complex)
    for ci, (i, j) in enumerate(basis):
        u = np.zeros(d); u[i] = 1
        v = np.zeros(d); v[j] = 1
        xu = x @ u; yv = y @ v; xv = x @ v; yu = y @ u
        out = 0.5 * ((np.outer(xu, yv) - np.outer(yv, xu))
                     + (np.outer(yu, xv) - np.outer(xv, yu)))
        for c2, (k, l) in enumerate(basis):
            M[c2, ci] = out[k, l]
    return M


rng = np.random.default_rng(7)
coef = rng.standard_normal(O)
M0 = np.einsum('o,oij->ij', coef, Eorb)
w_act = np.linalg.eigvals(M0)

A2 = np.zeros((6, 6), dtype=complex)
A11 = np.zeros((3, 3), dtype=complex)
B2_2 = np.zeros((3, 3), dtype=complex)
B2_11 = np.zeros((1, 1), dtype=complex)
M32 = np.zeros((6, 6), dtype=complex)
M3s = [np.zeros((3, 3), dtype=complex) for _ in range(3)]
M2s = [np.zeros((2, 2), dtype=complex) for _ in range(3)]
sii = [np.zeros((1, 1), dtype=complex) for _ in range(3)]
sij = [np.zeros((1, 1), dtype=complex) for _ in range(3)]
for oi, key in enumerate(keys):
    t, u = key
    c = coef[oi]
    x3t, y3u = B3[t], B3[u]
    x2t, y2u = BtM2[t], BtM2[u]
    lt, lu = lam[t], lam[u]
    if t != u:
        fac = 2.0 * c
        A2 += fac * sym2_op(x3t, y3u)
        A11 += fac * alt2_op(x3t, y3u)
        B2_2 += fac * sym2_op(x2t, y2u)
        B2_11 += fac * alt2_op(x2t, y2u)
        M32 += fac * 0.5 * (np.kron(x3t, y2u) + np.kron(y3u, x2t))
        for i in range(3):
            M3s[i] += fac * 0.5 * (x3t * lu[i] + y3u * lt[i])
            M2s[i] += fac * 0.5 * (x2t * lu[i] + y2u * lt[i])
            sii[i] += fac * lt[i] * lu[i]
        for p, (i, j) in enumerate([(0, 1), (0, 2), (1, 2)]):
            sij[p] += fac * 0.5 * (lt[i] * lu[j] + lt[j] * lu[i])
    else:
        fac = c
        A2 += fac * sym2_op(x3t, x3t)
        A11 += fac * alt2_op(x3t, x3t)
        B2_2 += fac * sym2_op(x2t, x2t)
        B2_11 += fac * alt2_op(x2t, x2t)
        M32 += fac * np.kron(x3t, x2t)
        for i in range(3):
            M3s[i] += fac * x3t * lt[i]
            M2s[i] += fac * x2t * lt[i]
            sii[i] += fac * lt[i] * lt[i]
        for p, (i, j) in enumerate([(0, 1), (0, 2), (1, 2)]):
            sij[p] += fac * lt[i] * lt[j]

blocks = [('S2M3_2', 6, 1, A2), ('S2M3_11', 3, 1, A11),
          ('S2M2_2', 3, 4, B2_2), ('S2M2_11', 1, 4, B2_11),
          ('M3M2', 6, 4, M32)]
for i in range(3):
    blocks.append(('M3s%d' % i, 3, 6, M3s[i]))
for i in range(3):
    blocks.append(('M2s%d' % i, 2, 12, M2s[i]))
for i in range(3):
    blocks.append(('sii%d' % i, 1, 9, sii[i]))
for p in range(3):
    blocks.append(('sij%d' % p, 1, 18, sij[p]))
print('number of blocks:', len(blocks), ' sum m^2:',
      sum(m * m for _, m, _, _ in blocks))

w_block = []
for name, m, d, M in blocks:
    ev = np.linalg.eigvals(M)
    for z in ev:
        w_block.extend([z] * d)
w_act = np.sort_complex(w_act)
w_block = np.sort_complex(np.array(w_block))
print('actual eigenvalues:', len(w_act), ' block-expanded eigenvalues:',
      len(w_block))
diff = np.max(np.abs(w_act - w_block))
print('MAX EIGENVALUE MULTISET DIFFERENCE:', diff)


def hist(w):
    keys = np.round(np.stack([w.real, w.imag], axis=1), 5)
    uq, cnt = np.unique(keys, axis=0, return_counts=True)
    return dict(sorted(Counter(cnt.tolist()).items()))


print('actual histogram:', hist(w_act))
print('block histogram:', hist(w_block))
