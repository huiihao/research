"""
Core tester for 4-unitarity (AME(8,4)) of flat states from 256x256 Hadamard matrices.

Conventions (documented so all numbers are reproducible):
  * H is a 256x256 complex Hadamard: |H_ij| = 1 and H H^dagger = 256 I.
  * The 8-party state amplitude tensor is
        A = (H/256).reshape((4,)*8)          (numpy C order)
    so row index r = i0*64 + i1*16 + i2*4 + i3 and
       column index c = i4*64 + i5*16 + i6*4 + i7  (MSB-first base-4 digits).
    i.e. parties 0,1,2,3 are the four most-significant base-4 digits of the row,
    parties 4,5,6,7 the four most-significant base-4 digits of the column.
  * For a 4-subset S of {0..7}, Sc = complement, and
        M_S = transpose(A, axes=S+Sc).reshape(256,256)
        rho_S = M_S M_S^dagger
        loss_S = || rho_S - I/256 ||_F^2
  * We use one representative per complement pair (the 4-subsets containing 0),
    i.e. 35 cuts.  M_{S^c} = M_S^T so the losses of S and S^c coincide.
  * A cut is "good" if loss_S < 1e-9.  A matrix is a full AME(8,4) candidate iff
    the total loss is < 1e-10 (which forces all 35 cuts exact).
"""
import numpy as np
from itertools import combinations

CUT_REPS = tuple(S for S in combinations(range(8), 4) if 0 in S)  # 35 cuts
assert len(CUT_REPS) == 35
EYE = np.eye(256, dtype=np.complex128)
GOOD_TOL = 1e-9


def popcount_parity(x):
    return bin(int(x)).count('1') & 1


def sylvester_hadamard(n=256):
    """H_2^{otimes log2 n}, row/col index bits in natural (MSB-first) order."""
    m = n.bit_length() - 1
    assert (1 << m) == n
    idx = np.arange(n, dtype=np.int64)
    par = np.array([[popcount_parity(i & j) for j in idx] for i in idx], dtype=np.int64)
    return 1 - 2 * par


def dft_hadamard(n=256):
    r = np.arange(n)
    return np.exp(2j * np.pi * np.outer(r, r) / n)


def fourier_ququart_power(k=4):
    """F_4^{otimes k} with F_4[j,l] = i^{j l}; order 4^k. BH(4^k,4)."""
    F4 = np.array([[1, 1, 1, 1],
                   [1, 1j, -1, -1j],
                   [1, -1, 1, -1],
                   [1, -1j, -1, 1j]], dtype=np.complex128)
    H = np.array([[1.0 + 0j]])
    for _ in range(k):
        H = np.kron(H, F4)
    return H


# ---------------- GF(2^8) arithmetic for the Singer difference set ----------
GF8_POLY = 0x11D  # x^8 + x^4 + x^3 + x^2 + 1 (primitive)


def gf8_mul(a, b):
    r = 0
    while b:
        if b & 1:
            r ^= a
        b >>= 1
        a <<= 1
        if a & 0x100:
            a ^= GF8_POLY
    return r


def gf8_pow(a, e):
    r = 1
    while e:
        if e & 1:
            r = gf8_mul(r, a)
        a = gf8_mul(a, a)
        e >>= 1
    return r


def gf8_trace(x):
    """Absolute trace GF(2^8) -> GF(2), returned as 0/1."""
    s = 0
    y = x
    for _ in range(8):
        s ^= y
        y = gf8_mul(y, y)
    return s & 1


def singer_difference_set_z255(alpha=2):
    """D = { i in Z_255 : Tr(alpha^i) = 0 }; a (255,127,63) difference set."""
    D = []
    x = 1
    for i in range(255):
        if gf8_trace(x) == 0:
            D.append(i)
        x = gf8_mul(x, alpha)
    assert len(D) == 127
    return set(D)


def hadamard_from_difference_set(D, v, sign=+1, transpose=False):
    """
    Standard Hadamard 2-design construction of a Hadamard matrix of order v+1
    from a (v, (v-1)/2, (v-3)/4) difference set D in an abelian group of order v.

    N[g,h] = 1 if sign*(h-g) mod v is in D.
    S = 2N - 1, H = [[1, 1^T],[1, S]]   (extra row/col indexed 0).
    """
    Dset = set(D)
    N = np.zeros((v, v), dtype=np.int64)
    for g in range(v):
        for h in range(v):
            d = (sign * (h - g)) % v
            if d in Dset:
                N[g, h] = 1
    S = 2 * N - 1
    if transpose:
        S = S.T
    H = np.ones((v + 1, v + 1), dtype=np.int64)
    H[1:, 1:] = S
    return H


# ---------------- testing -------------------------------------------------
def hadamard_residual(H):
    H = np.asarray(H, dtype=np.complex128)
    return float(np.max(np.abs(H @ H.conj().T - 256.0 * np.eye(256))))


def losses_from_H(H, reps=CUT_REPS, order='msb'):
    """
    order='msb': digit k = (index >> (2*(3-k))) & 3  (numpy reshape of the 256 axis).
    order='lsb': digit k = (index >> (2*k)) & 3.
    """
    H = np.asarray(H, dtype=np.complex128)
    assert H.shape == (256, 256)
    if order == 'msb':
        A = H.reshape((4,) * 8) / 256.0
    elif order == 'lsb':
        # reshape gives axes (i3,i2,i1,i0) MSB-first; reorder to (i0,i1,i2,i3)
        A = H.reshape((4,) * 8)
        A = A.transpose(3, 2, 1, 0, 7, 6, 5, 4)
        A = A / 256.0
    else:
        raise ValueError(order)
    out = {}
    for S in reps:
        Sc = tuple(i for i in range(8) if i not in S)
        M = np.transpose(A, S + Sc).reshape(256, 256)
        rho = M @ M.conj().T
        out[S] = float(np.sum(np.abs(rho - EYE / 256.0) ** 2))
    return out


def summarize(H, name='', reps=CUT_REPS, order='msb', verbose=True):
    H = np.asarray(H, dtype=np.complex128)
    res = hadamard_residual(H)
    losses = losses_from_H(H, reps, order=order)
    vals = np.array([losses[S] for S in reps])
    good = int(np.sum(vals < GOOD_TOL))
    total = float(vals.sum())
    bad = sorted([(float(losses[S]), S) for S in reps if losses[S] >= GOOD_TOL],
                 reverse=True)
    if verbose:
        print(f"{name:45s} Hres={res:.2e} good={good:2d}/35 "
              f"total={total:.10f} (= {total*256:.6f}/256)")
        if bad:
            print("    worst bad cuts:")
            for l, S in bad[:6]:
                print(f"      S={S} loss={l:.8f}")
    return dict(name=name, had_residual=res, good=good, total=total,
                losses=losses, worst_bad=bad, order=order)
