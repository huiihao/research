"""
Latin-square Bush-type construction of order 256 (n = 16).

Theorem (Kharaghani / standard): Let H be a Hadamard matrix of order n with
column 0 equal to the all-ones vector, and let L be a Latin square of order n
on symbols 0..n-1 with constant diagonal 0.  Put C_l = c_l c_l^T for c_l the
l-th column of H.  Then
       K[(i,a),(j,b)] = C_{L_{ij}}[a,b] = H[a,L_{ij}] H[b,L_{ij}]
is a Bush-type Hadamard matrix of order n^2:
   * diagonal blocks i=i are C_0 = J_n,
   * off-diagonal blocks C_l (l != 0) have zero row and column sums,
   * K K^T = n^2 I.
Complex analogue (Butson): for H with entries in mu_4 and column 0 all ones,
       K[(i,a),(j,b)] = H[a,L_{ij}] * conj(H[b,L_{ij}])
is a complex Hadamard with entries in mu_4, diagonal blocks J, off-diagonal
zero row/column sums: a Bush-type BH(256,4).

For n = 16 = 2u this gives order 256 = 4u^2 with block size 16 = 2u (u=8).
The group construction with L_{ij} = j - i is the block-circulant special case.
"""
import itertools
import numpy as np
import core
from bush_groups import (make_z16, make_abelian, make_d16, make_q16,
                         make_sd16, make_modular16)


# --------------------------------------------------------------------------
# Latin squares
# --------------------------------------------------------------------------
def latin_right_division(elements, mul, inv):
    """L[i][j] = index of elements[j] * elements[i]^{-1}; diagonal = identity 0."""
    n = len(elements)
    idx = {e: i for i, e in enumerate(elements)}
    L = [[0] * n for _ in range(n)]
    for i in range(n):
        ii = inv(elements[i])
        for j in range(n):
            L[i][j] = idx[mul(elements[j], ii)]
    return L


def check_latin(L):
    n = len(L)
    for i in range(n):
        if sorted(L[i]) != list(range(n)):
            return False
    for j in range(n):
        if sorted(L[i][j] for i in range(n)) != list(range(n)):
            return False
    return all(L[i][i] == 0 for i in range(n))


# ----- octonion loop of order 16 (units of the octonions, non-associative) --
_FANO = [(1, 2, 3), (1, 4, 5), (1, 7, 6), (2, 4, 6), (2, 5, 7), (3, 4, 7), (3, 6, 5)]


def _basis_product(i, j):
    """e_i e_j = sign * e_k for i,j in 1..7, i != j."""
    if i == j:
        return -1, 0
    for (a, b, c) in _FANO:
        if (i, j) == (a, b):
            return +1, c
        if (i, j) == (b, c):
            return +1, a
        if (i, j) == (c, a):
            return +1, b
        if (i, j) == (b, a):
            return -1, c
        if (i, j) == (c, b):
            return -1, a
        if (i, j) == (a, c):
            return -1, b
    raise ValueError((i, j))


def octonion_loop():
    # elements (s, i), s in {+1,-1}, i in 0..7 ; identity (1,0)
    els = [(1, 0), (-1, 0)] + [(s, i) for i in range(1, 8) for s in (1, -1)]
    assert len(els) == 16
    assert len(set(els)) == 16
    # put identity first and enumerate others arbitrarily
    def mul(a, b):
        s, i = a; t, j = b
        if i == 0:
            return (s * t, j)
        if j == 0:
            return (s * t, i)
        e, k = _basis_product(i, j)
        return (s * t * e, k)
    def inv(a):
        s, i = a
        if i == 0:
            return (s, 0)
        return (-s, i)
    return els, mul, inv


# --------------------------------------------------------------------------
# Hadamard matrices of order 16 (real and mu_4)
# --------------------------------------------------------------------------
def normalize_col0(H):
    """Multiply rows by +-1 so that column 0 is all +1 (entries must be +-1)."""
    H = np.array(H)
    signs = H[:, 0].copy()
    assert np.all(np.abs(signs) == 1)
    return H * signs[:, None] if np.isrealobj(H) else H * signs[:, None]


def h16_sylvester():
    return core.sylvester_hadamard(16)


def gf16_mul(a, b):
    poly = 0x13  # x^4 + x + 1
    r = 0
    while b:
        if b & 1:
            r ^= a
        b >>= 1
        a <<= 1
        if a & 0x10:
            a ^= poly
    return r


def gf16_trace(x):
    s = 0
    y = x
    for _ in range(4):
        s ^= y
        y = gf16_mul(y, y)
    return s & 1


def h16_singer_design():
    """Hadamard matrix of order 16 from the (15,7,3) Singer difference set (PG(3,2))."""
    D = set()
    x = 1
    for i in range(15):
        if gf16_trace(x) == 0:
            D.add(i)
        x = gf16_mul(x, 2)
    assert len(D) == 7
    N = np.zeros((15, 15), dtype=np.int64)
    for g in range(15):
        for h in range(15):
            if (h - g) % 15 in D:
                N[g, h] = 1
    S = 2 * N - 1
    H = np.ones((16, 16), dtype=np.int64)
    H[1:, 1:] = S
    assert np.array_equal(H @ H.T, 16 * np.eye(16, dtype=np.int64))
    return H


def hyperplanes_gf2_2():
    planes, seen = [], set()
    for f in range(1, 4):
        H = tuple(sorted(x for x in range(4) if bin(f & x).count('1') % 2 == 0))
        if H not in seen:
            seen.add(H); planes.append(H)
    assert len(planes) == 3
    return planes


def h16_mcfarland_menon(elsK, mulK, invK, assignment):
    """(16,6,2) McFarland/Menon difference set in Z_2^2 x K, H = 2N - J."""
    planes = hyperplanes_gf2_2()
    nid = [k for k in elsK if k != elsK[0]]
    assert len(nid) == 3 and sorted(assignment) == [0, 1, 2]
    D = set()
    for i, P in enumerate(planes):
        a = nid[assignment[i]]
        for x in P:
            D.add((x, a))
    els = [(e, k) for k in elsK for e in range(4)]
    idx = {x: i for i, x in enumerate(els)}
    def mul(a, b):
        return (a[0] ^ b[0], mulK(a[1], b[1]))
    def inv(a):
        return (a[0], invK(a[1]))
    N = np.zeros((16, 16), dtype=np.int64)
    for j, h in enumerate(els):
        for i, g in enumerate(els):
            if mul(h, inv(g)) in D:
                N[i, j] = 1
    H = 2 * N - 1
    assert np.array_equal(H @ H.T, 16 * np.eye(16, dtype=np.int64))
    return H


def h16_complex_variants():
    F4 = np.array([[1, 1, 1, 1],
                   [1, 1j, -1, -1j],
                   [1, -1, 1, -1],
                   [1, -1j, -1, 1j]], dtype=np.complex128)
    H4 = np.array([[1, 1, 1, 1],
                   [1, -1, 1, -1],
                   [1, 1, -1, -1],
                   [1, -1, -1, 1]], dtype=np.complex128)
    out = {}
    for name, A, B in [('F4xF4', F4, F4), ('F4xH4', F4, H4), ('H4xF4', H4, F4)]:
        H = np.kron(A, B)
        assert np.allclose(H @ H.conj().T, 16 * np.eye(16))
        assert np.all(H[:, 0] == 1)
        out[name] = H
    return out


# --------------------------------------------------------------------------
# Bush matrix from (H, L)
# --------------------------------------------------------------------------
def build_bush_latin(H, L):
    n = H.shape[0]
    H = np.asarray(H)
    if not np.iscomplexobj(H):
        H = H.astype(np.int64)
    else:
        H = H.astype(np.complex128)
    dtype = np.complex128 if np.iscomplexobj(H) else np.int64
    Hb = np.zeros((n * n, n * n), dtype=dtype)
    cols = [H[:, l] for l in range(n)]
    for i in range(n):
        for j in range(n):
            l = L[i][j]
            c = cols[l]
            blk = np.outer(c, np.conj(c))
            Hb[i * n:(i + 1) * n, j * n:(j + 1) * n] = blk
    return Hb


def check_bush_latin(Hb, n, complex_case=False):
    diag_ok = off_ok = True
    for i in range(n):
        for j in range(n):
            B = Hb[i * n:(i + 1) * n, j * n:(j + 1) * n]
            if i == j:
                diag_ok &= bool(np.allclose(B, 1))
            else:
                off_ok &= bool(np.allclose(B.sum(axis=0), 0) and np.allclose(B.sum(axis=1), 0))
    if complex_case:
        had = bool(np.allclose(Hb @ Hb.conj().T, n * n * np.eye(n * n)))
    else:
        had = bool(np.array_equal(Hb @ Hb.T, n * n * np.eye(n * n, dtype=np.int64)))
    return dict(diag=diag_ok, offdiag=off_ok, hadamard=had)


def group_latins():
    groups = {
        'Z16': make_z16(),
        'Z8xZ2': make_abelian([8, 2]),
        'Z4xZ4': make_abelian([4, 4]),
        'Z4xZ2xZ2': make_abelian([4, 2, 2]),
        'Z2^4': make_abelian([2, 2, 2, 2]),
        'D16': make_d16(),
        'Q16': make_q16(),
        'SD16': make_sd16(),
        'M16': make_modular16(),
    }
    out = {}
    for name, (els, mul, inv) in groups.items():
        L = latin_right_division(els, mul, inv)
        assert check_latin(L), name
        out[name] = L
    els, mul, inv = octonion_loop()
    L = latin_right_division(els, mul, inv)
    assert check_latin(L), 'octonion'
    out['OctonionLoop'] = L
    return out


if __name__ == '__main__':
    import time
    t00 = time.time()
    latins = group_latins()
    print("Latin squares:", list(latins))

    h16s = {}
    h16s['Sylvester'] = h16_sylvester()
    h16s['Singer(15,7,3)'] = h16_singer_design()
    for gname, (elsK, mulK, invK) in [('Z4', make_abelian([4])), ('Z2^2', make_abelian([2, 2]))]:
        for perm in itertools.permutations(range(3)):
            H = h16_mcfarland_menon(elsK, mulK, invK, perm)
            H = normalize_col0(H)
            assert np.all(H[:, 0] == 1)
            h16s[f'Mcf16_{gname}_{perm}'] = H
    h16s.update({f'C_{k}': v for k, v in h16_complex_variants().items()})

    for hname, H in h16s.items():
        complex_case = bool(np.iscomplexobj(H))
        # verify order 16 Hadamard and column 0 all ones
        if complex_case:
            assert np.allclose(H @ H.conj().T, 16 * np.eye(16)), hname
            assert np.allclose(H[:, 0], 1), hname
        else:
            assert np.array_equal(H @ H.T, 16 * np.eye(16, dtype=np.int64)), hname
            assert np.all(H[:, 0] == 1), hname
        for lname, L in latins.items():
            Hb = build_bush_latin(H, L)
            chk = check_bush_latin(Hb, 16, complex_case)
            tag = f"BushLatin(H={hname}, L={lname})"
            assert chk['hadamard'] and chk['diag'] and chk['offdiag'], (tag, chk)
            core.summarize(Hb, tag)
    print(f"total time {time.time()-t00:.1f}s")
