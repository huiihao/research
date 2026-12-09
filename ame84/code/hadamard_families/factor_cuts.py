"""
Factor-cut analysis: 4-party (H_16) and 6-party (H_64) flat states.

For H = A_{4^a} (x) B_{4^b}, an 8-party 4-cut S = S_A u S_B is good iff the
induced partial cuts of A and B are both maximally mixed.  Hence the good
4-cut count of a tensor-product H_256 is controlled by the good cut counts of
its factors at the complementary sizes.

Most relevant: H_256 = H_4 (x) B_64.  A 4-cut must take exactly one party from
the H_4 factor (2 choices), and a good 3-cut of the 6-party state B.  The number
of good 4-cut complement pairs of H is then exactly gamma(B) = number of good
3-subsets of B (out of 20).  Sylvester B_64 has gamma = 8 (transversals of the
3-pair matching).  Any B_64 with gamma > 8 would give >8 good 4-cuts.
"""
import itertools
import numpy as np
import core


def cut_loss(H, k, S):
    """H: 4^k x 4^k Hadamard; 2k parties; loss of reshuffling on party set S."""
    H = np.asarray(H, dtype=np.complex128)
    A = H.reshape((4,) * (2 * k)) / (4.0 ** k)
    Sc = tuple(i for i in range(2 * k) if i not in S)
    dS, dSc = 4 ** len(S), 4 ** len(Sc)
    M = np.transpose(A, tuple(S) + Sc).reshape(dS, dSc)
    if dS <= dSc:
        R = M @ M.conj().T
        d = dS
    else:
        R = M.conj().T @ M
        d = dSc
    return float(np.sum(np.abs(R - np.eye(d) / d) ** 2))


def good_subsets(H, k, size):
    out = []
    for S in itertools.combinations(range(2 * k), size):
        if cut_loss(H, k, S) < 1e-9:
            out.append(S)
    return out


# ---------- order-8 groups ----------
def make_z8():
    return list(range(8)), (lambda a, b: (a + b) % 8), (lambda a: (-a) % 8)


def make_ab8(mods):
    els = list(itertools.product(*[range(q) for q in mods]))
    def add(a, b):
        return tuple((x + y) % q for x, y, q in zip(a, b, mods))
    def neg(a):
        return tuple((-x) % q for x, q in zip(a, mods))
    return els, add, neg


def make_d8():
    # r^4=s^2=1, s r s = r^{-1}; elements r^k s^e
    els = [(k, e) for e in range(2) for k in range(4)]
    def mul(a, b):
        k, e = a; l, d = b
        return ((k + (-1) ** e * l) % 4, (e + d) % 2)
    def inv(a):
        k, e = a
        return ((-(-1) ** e * k) % 4, e)
    return els, mul, inv


def make_q8():
    # i^4=1, j^2=i^2, j i j^{-1}=i^{-1}; elements i^k j^e
    els = [(k, e) for e in range(2) for k in range(4)]
    def mul(a, b):
        k, e = a; l, d = b
        s = e + d
        return ((k + (-1) ** e * l + (2 if s == 2 else 0)) % 4, s % 2)
    def inv(a):
        k, e = a
        if e == 0:
            return ((-k) % 4, 0)
        return ((k + 2) % 4, 1)
    return els, mul, inv


G8 = {
    'Z8': make_z8(),
    'Z4xZ2': make_ab8([4, 2]),
    'Z2^3': make_ab8([2, 2, 2]),
    'D8': make_d8(),
    'Q8': make_q8(),
}


# ---------- H_16 variants (reuse bush_latin) ----------
def h16_variants():
    from bush_latin import (h16_sylvester, h16_singer_design,
                            h16_mcfarland_menon, normalize_col0,
                            h16_complex_variants)
    out = {'Sylvester': h16_sylvester(), 'Singer': h16_singer_design(),
           'DFT16': core.dft_hadamard(16)}
    for gn, (e, m, i) in [('Z4', make_ab8([4])), ('Z2^2', make_ab8([2, 2]))]:
        H = normalize_col0(h16_mcfarland_menon(e, m, i, (0, 1, 2)))
        out[f'McF16_{gn}'] = H
    out.update({'C_' + k: v for k, v in h16_complex_variants().items()})
    return out


# ---------- H_64 variants ----------
def h64_sylvester():
    return core.sylvester_hadamard(64)


def h64_dft():
    return core.dft_hadamard(64)


def gf64_mul(a, b, poly=0x43):
    r = 0
    while b:
        if b & 1:
            r ^= a
        b >>= 1
        a <<= 1
        if a & 0x40:
            a ^= poly
    return r


def gf64_trace(x):
    s, y = 0, x
    for _ in range(6):
        s ^= y
        y = gf64_mul(y, y)
    return s & 1


def h64_singer():
    """Hadamard of order 64 from the (63,31,15) Singer difference set in Z_63."""
    D = set()
    x = 1
    for i in range(63):
        if gf64_trace(x) == 0:
            D.add(i)
        x = gf64_mul(x, 2)
    assert len(D) == 31
    N = np.zeros((63, 63), dtype=np.int64)
    for g in range(63):
        for h in range(63):
            if (h - g) % 63 in D:
                N[g, h] = 1
    S = 2 * N - 1
    H = np.ones((64, 64), dtype=np.int64)
    H[1:, 1:] = S
    assert np.array_equal(H @ H.T, 64 * np.eye(64, dtype=np.int64))
    return H


def hyperplanes_gf2_3():
    planes, seen = [], set()
    for f in range(1, 8):
        P = tuple(sorted(x for x in range(8) if bin(f & x).count('1') % 2 == 0))
        if P not in seen:
            seen.add(P); planes.append(P)
    assert len(planes) == 7 and all(len(P) == 4 for P in planes)
    return planes


def h64_mcfarland(elsK, mulK, invK, assignment=None):
    """(64,28,12) McFarland Menon difference set in Z_2^3 x K; H = 2N - J."""
    planes = hyperplanes_gf2_3()
    nid = [k for k in elsK if k != elsK[0]]
    assert len(nid) == 7
    if assignment is None:
        assignment = list(range(7))
    D = set()
    for i, P in enumerate(planes):
        a = nid[assignment[i]]
        for x in P:
            D.add((x, a))
    els = [(e, k) for k in elsK for e in range(8)]
    def mul(a, b):
        return (a[0] ^ b[0], mulK(a[1], b[1]))
    def inv(a):
        return (a[0], invK(a[1]))
    Dset = D
    N = np.zeros((64, 64), dtype=np.int64)
    for j, h in enumerate(els):
        for i, g in enumerate(els):
            if mul(h, inv(g)) in Dset:
                N[i, j] = 1
    H = 2 * N - 1
    assert np.array_equal(H @ H.T, 64 * np.eye(64, dtype=np.int64))
    return H


def h64_bush_latin(H8, L):
    n = H8.shape[0]
    H8 = np.asarray(H8)
    Hb = np.zeros((n * n, n * n), dtype=H8.dtype)
    cols = [H8[:, l] for l in range(n)]
    for i in range(n):
        for j in range(n):
            c = cols[L[i][j]]
            Hb[i * n:(i + 1) * n, j * n:(j + 1) * n] = np.outer(c, c)
    assert np.array_equal(Hb @ Hb.T, n * n * np.eye(n * n, dtype=np.int64))
    return Hb


def group_latins8():
    from bush_latin import latin_right_division, check_latin
    out = {}
    for name, (els, mul, inv) in G8.items():
        L = latin_right_division(els, mul, inv)
        assert check_latin(L), name
        out[name] = L
    return out


def all_h64():
    out = {}
    out['Sylvester64'] = h64_sylvester()
    out['DFT64'] = h64_dft()
    out['Singer64'] = h64_singer()
    # McFarland order 64
    for name, (elsK, mulK, invK) in G8.items():
        out[f'McF64_{name}'] = h64_mcfarland(elsK, mulK, invK)
    # Bush order 64 from H8 and Latin squares of order 8
    H8 = core.sylvester_hadamard(8)
    for name, L in group_latins8().items():
        out[f'Bush64_{name}'] = h64_bush_latin(H8, L)
    # tensor products H_4 (x) H_16 and F_4 (x) H_16
    H4 = core.sylvester_hadamard(4)
    F4 = np.array([[1, 1, 1, 1], [1, 1j, -1, -1j], [1, -1, 1, -1], [1, -1j, -1, 1j]], dtype=complex)
    for name, H16 in h16_variants().items():
        out[f'H4x{name}'] = np.kron(H4, H16)
        out[f'F4x{name}'] = np.kron(F4, H16)
    # other tensor products
    out['H8xH8'] = np.kron(core.sylvester_hadamard(8), core.sylvester_hadamard(8))
    out['H2xH32'] = np.kron(core.sylvester_hadamard(2), core.sylvester_hadamard(32))
    return out


if __name__ == '__main__':
    print("=== H_16: good 2-subsets (of 6) and good 1-subsets (of 4) ===")
    for name, H in h16_variants().items():
        g2 = good_subsets(H, 2, 2)
        g1 = good_subsets(H, 2, 1)
        print(f"  {name:14s} good2={len(g2):2d}/6  good1={len(g1)}/4  cuts2={g2}")
    print()
    print("=== H_64: good 3-subsets (of 20) ===")
    res = {}
    for name, H in all_h64().items():
        g3 = good_subsets(H, 3, 3)
        res[name] = g3
        print(f"  {name:22s} gamma={len(g3):2d}/20  {g3}")
    best = max(res.items(), key=lambda kv: len(kv[1]))
    print("\nBest gamma:", best[0], len(best[1]))
