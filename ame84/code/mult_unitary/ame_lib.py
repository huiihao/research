"""Core utilities for AME(8,4) experiments (state-tensor centric).

An 8-leg state tensor T has shape (4,)*8 and is normalized: sum |T|^2 = 1.
Parties 0..3 are the row index digits, parties 4..7 the column index digits.
A 4|4 cut S is perfect iff rho_S = M M^dagger = I/256, M = T transposed/reshaped.

For a flat state T = omega^E / 256 with omega = exp(2 pi i/256) and integer E:
the cut is exactly perfect iff for every row pair the histogram n_j of
Delta = E[r,c]-E[r',c] mod 256 over columns satisfies n_j = n_{j+128}
(cyclotomic test with Phi_256(t) = t^128+1).
"""
import numpy as np
import itertools

D = 4
N = 8
HALF = 256

def cuts():
    out = []
    for S in itertools.combinations(range(N), 4):
        comp = tuple(sorted(set(range(N)) - set(S)))
        if comp not in out:
            out.append(S)
    return out

CUTS = cuts()
assert len(CUTS) == 35
CUT_INDEX = {tuple(sorted(S)): i for i, S in enumerate(CUTS)}

# ---------------- numerical evaluation on state tensors ----------------
def devs_T(T, cuts_list=None):
    """Purity deviations ||rho_S - I/256||_F^2 for each 4|4 cut of a normalized state."""
    if cuts_list is None:
        cuts_list = CUTS
    T = np.asarray(T)
    out = np.empty(len(cuts_list))
    for i, S in enumerate(cuts_list):
        comp = [k for k in range(N) if k not in S]
        M = T.transpose(list(S) + comp).reshape(HALF, HALF)
        R = M @ M.conj().T - np.eye(HALF) / HALF
        out[i] = float(np.vdot(R, R).real)
    return out

def cut_rank(T, S, tol=1e-7):
    comp = [k for k in range(N) if k not in S]
    M = np.asarray(T).reshape((D,) * N).transpose(list(S) + comp).reshape(HALF, HALF)
    sv = np.linalg.svd(M, compute_uv=False)
    return int((sv > tol).sum()), sv

def all_ranks(T, tol=1e-7):
    return np.array([cut_rank(T, S, tol)[0] for S in CUTS])

def good_cuts_T(T, tol=1e-10):
    d = devs_T(T)
    return [CUTS[i] for i in range(35) if d[i] < tol], d

def state_from_matrix(U):
    """Interprets a 256x256 matrix U with |U_xy| = 1/16 as the multi-unitary
    flattening of a state: T = U/16."""
    return np.asarray(U).reshape(HALF, HALF) / 16.0

def state_from_flat_phase(E8):
    """T = exp(2 pi i E8/256)/256 for integer exponent tensor E8 (values mod 256)."""
    E8 = np.asarray(E8) % 256
    return np.exp(2j * np.pi * E8 / 256.0) / 256.0

# ---------------- exact criterion ----------------
def cut_exact_ok(ME, block=32):
    """ME: integer (256,256) exponents mod 256. True iff the cut is exactly perfect."""
    ME = np.asarray(ME) % 256
    for r0 in range(0, 255, block):
        r1 = min(255, r0 + block)              # last row r=255 has no r'>r
        D = (ME[r0:r1, None, :] - ME[None, :, :]) % 256
        for k in range(r1 - r0):
            r = r0 + k
            if r + 1 >= 256:
                continue
            Dk = D[k][r + 1:]
            off = np.arange(Dk.shape[0], dtype=np.int64)[:, None] * 256
            n = np.bincount((Dk.astype(np.int64) + off).ravel(),
                            minlength=Dk.shape[0] * 256).reshape(Dk.shape[0], 256)
            if not np.array_equal(n[:, :128], n[:, 128:]):
                return False
    return True

def exact_good_cuts(E8, verbose=False):
    """E8: 8-leg integer exponent tensor; state = omega^E8/256, omega primitive 256th."""
    E8 = np.asarray(E8) % 256
    good = []
    for S in CUTS:
        comp = [k for k in range(N) if k not in S]
        ME = E8.transpose(list(S) + comp).reshape(HALF, HALF)
        if cut_exact_ok(ME):
            good.append(S)
        elif verbose:
            print("  fails exactly:", S, flush=True)
    return good

# ---------------- candidate families (all return normalized state tensors) ----------------
def zeta(m):
    return np.exp(2j * np.pi / m)

def digits():
    return np.array(list(itertools.product(range(4), repeat=4)), dtype=np.int64)

def E_dft(m):
    """Exponent tensor of the size-256 DFT with root of order m (m | 256):
    E[x,y] = x*y mod m.  State = zeta_m^E / 256."""
    x = np.arange(256, dtype=np.int64)
    return (x[:, None] * x[None, :]) % m

def state_dft(m):
    E = E_dft(m)
    return np.exp(2j * np.pi * E / m) / 256.0

def state_tensor_dft4():
    """F4^{otimes 4} state on 8 ququarts: product of 4 Bell pairs (rows/cols paired)."""
    F = np.array([[1j ** (a * b) for b in range(4)] for a in range(4)]) / 2.0
    U = np.kron(np.kron(F, F), np.kron(F, F))   # entries modulus 1/16
    return (U / 16.0).reshape((4,) * 8)         # state amplitude 1/256

def state_bichar(C, m=4):
    """Flat state with exponent x^T C y over Z_4^4, phases of order m."""
    X = digits()
    E = ((X @ np.asarray(C)) % m @ X.T) % m
    return np.exp(2j * np.pi * E / m) / 256.0

def state_group_developed(phases):
    """T[x,y] = phases[(x-y) mod 4]/256 with x,y base-4 digit tuples (flat state)."""
    X = digits()
    phases = np.asarray(phases)
    E = np.zeros((256, 256), dtype=np.int64)
    for a in range(256):
        d = (X[a][None, :] - X) % 4
        E[a] = phases[d[:, 0], d[:, 1], d[:, 2], d[:, 3]]
    return np.exp(2j * np.pi * E / 4) / 256.0

def state_permutation(pi, phases=None):
    """Minimal-support (256 terms) state: T[X, pi(X)] = 1/16."""
    T = np.zeros((256, 256), dtype=complex)
    pi = np.asarray(pi)
    T[np.arange(256), pi] = 1.0 / 16.0
    if phases is not None:
        T[np.arange(256), pi] *= np.asarray(phases)
    return T

def state_PF4(pi):
    """T = P F4^{otimes 4}/16 (Bruzda-Helwig k=4 ansatz); LU-equivalent to state_permutation."""
    F = np.array([[1j ** (a * b) for b in range(4)] for a in range(4)]) / 2.0
    U = np.kron(np.kron(F, F), np.kron(F, F))   # entries 1/16
    return U[np.asarray(pi), :] / 16.0          # P on rows, state amplitude 1/256

def state_diagonal(d):
    """Minimal-support state sum_k d_k |k,k>/16."""
    T = np.zeros((256, 256), dtype=complex)
    T[np.arange(256), np.arange(256)] = np.asarray(d)
    return T / 16.0

def _ame44():
    mul2 = [0, 2, 3, 1]
    A = np.zeros((4,)*4, dtype=complex)
    for x in range(4):
        for y in range(4):
            A[x, y, x ^ y, x ^ mul2[y]] = 0.25
    return A
AME44 = _ame44()

def state_product_blocks(P1, P2):
    """Product of two AME(4,4) states on the party blocks P1, P2 (4+4)."""
    sh1 = [4 if i in P1 else 1 for i in range(8)]
    sh2 = [4 if i in P2 else 1 for i in range(8)]
    assert sorted(list(P1) + list(P2)) == list(range(8))
    return (AME44.reshape(sh1) * AME44.reshape(sh2)).reshape((4,) * 8)

def random_bijection(seed=None):
    return np.random.default_rng(seed).permutation(256)
