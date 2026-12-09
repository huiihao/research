"""Core utilities for flat-Hadamard AME(8,4) searches.

Conventions (matching D:/lefttosolve/agents/mult_unitary/ame_lib.py):
  * 8 parties, local dimension 4, 256-dim row/col index.
  * A flat state is given by a 256x256 matrix H with |H_rc| = 1:
        T = H / 256          (state tensor, shape (4,)*8, sum |T|^2 = 1)
    Party 0..3 are the base-4 digits of the row index r (party 0 most
    significant after reshape), parties 4..7 the digits of the column
    index c.  The 4|4 cut S is evaluated as
        M_S = T.transpose(S + comp).reshape(256,256)
        dev_S = || M_S M_S^dagger - I/256 ||_F^2
  * "good cut" means dev_S < TOL_GOOD (default 1e-9).
  * loss = sum_S dev_S.  The team writes losses as (256*loss)/256, e.g.
    the 256-DFT has sum dev = 2.5247 = 646.3/256.

Exact criterion: if H = zeta_m^E with integer exponent matrix E (m a power
of two) then cut S is exactly perfect iff for every pair of rows r != r'
the histogram n_j of (E[r,c]-E[r',c]) mod m over c satisfies
n_j = n_{j+m/2} (cyclotomic polynomial Phi_m(t) = t^(m/2)+1).
"""
import itertools
import numpy as np

D = 4
NPARTY = 8
NEG = 256            # 4^4
TOL_GOOD = 1e-9


def _make_cuts():
    out = []
    for S in itertools.combinations(range(NPARTY), 4):
        comp = tuple(sorted(set(range(NPARTY)) - set(S)))
        if comp not in out:
            out.append(S)
    return out


CUTS = _make_cuts()
COMPS = [tuple(k for k in range(NPARTY) if k not in S) for S in CUTS]
assert len(CUTS) == 35


# ---------------------------------------------------------------- metric
def devs_T(T, cuts_list=None):
    """Purity deviations for an 8-leg state tensor (shape (4,)*8)."""
    if cuts_list is None:
        cuts_list = CUTS
    T = np.asarray(T)
    A = T.reshape((D,) * NPARTY)
    out = np.empty(len(cuts_list))
    for i, S in enumerate(cuts_list):
        comp = [k for k in range(NPARTY) if k not in S]
        M = A.transpose(list(S) + comp).reshape(NEG, NEG)
        R = M @ M.conj().T - np.eye(NEG) / NEG
        out[i] = float(np.vdot(R, R).real)
    return out


def tensor_from_H(H):
    """H: 256x256, |H|=1 (or any complex matrix). Returns normalized tensor."""
    return np.asarray(H).reshape((D,) * NPARTY) / 256.0


def devs_H(H, cuts_list=None):
    return devs_T(tensor_from_H(H), cuts_list)


def good_count(H, tol=TOL_GOOD):
    d = devs_H(H)
    return int((d < tol).sum()), d


def loss_of(H):
    return float(devs_H(H).sum())


# ------------------------------------------------- exact (root-of-unity)
def cut_exact_ok_m(ME, m, block=32):
    """ME: integer (256,256) exponent matrix mod m. True iff for every row
    pair the histogram of Delta E mod m is symmetric j <-> j+m/2
    (valid for m a power of two; Phi_m(t) = t^(m/2) + 1)."""
    ME = np.asarray(ME, dtype=np.int64) % m
    half = m // 2
    for r0 in range(0, NEG - 1, block):
        r1 = min(NEG - 1, r0 + block)
        D = (ME[r0:r1, None, :] - ME[None, :, :]) % m
        for k in range(r1 - r0):
            r = r0 + k
            if r + 1 >= NEG:
                continue
            Dk = D[k][r + 1:]
            off = np.arange(Dk.shape[0], dtype=np.int64)[:, None] * m
            n = np.bincount((Dk + off).ravel(),
                            minlength=Dk.shape[0] * m).reshape(Dk.shape[0], m)
            if not np.array_equal(n[:, :half], n[:, half:]):
                return False
    return True


def exact_good_cuts_E(E, m):
    """E: integer (256,256) exponent matrix (mod m), H = exp(2 pi i E/m).
    Returns boolean array len 35: cut exactly perfect (cyclotomic test)."""
    E = np.asarray(E, dtype=np.int64) % m
    E8 = E.reshape((D,) * NPARTY)
    good = np.zeros(len(CUTS), dtype=bool)
    for i, S in enumerate(CUTS):
        comp = COMPS[i]
        ME = E8.transpose(list(S) + list(comp)).reshape(NEG, NEG)
        good[i] = cut_exact_ok_m(ME, m)
    return good


def exponent_from_H(H, m):
    """Recover integer exponents E mod m if H = exp(2 pi i E / m)."""
    H = np.asarray(H)
    E = np.rint(np.angle(H) * m / (2.0 * np.pi)).astype(np.int64) % m
    back = np.exp(2j * np.pi * E / m)
    err = np.max(np.abs(H - back)) if H.size else 0.0
    if err > 1e-7:
        raise ValueError(f"entries not on {m}-th roots (max err {err:.2e})")
    return E


# ------------------------------------------------------------ families
def digits():
    """(256,4) array of base-4 digits, most significant first."""
    return np.array(list(itertools.product(range(4), repeat=4)), dtype=np.int64)


X = digits()


def H_dft(m=256):
    """256-DFT with root order m: H[r,c] = exp(2 pi i r c / m)."""
    r = np.arange(256, dtype=np.int64)
    E = (r[:, None] * r[None, :]) % m
    return np.exp(2j * np.pi * E / m), E


def H_sylvester():
    """Sylvester H_2^{otimes 8} (entries +-1)."""
    from scipy.linalg import hadamard
    return hadamard(256).astype(np.int64)


def H_tensor_f4():
    """F_4^{otimes 4}: H[r,c] = i^{sum_k a_k b_k}, digits of r,c."""
    E = (X @ X.T) % 4
    return np.exp(0.5j * np.pi * E), E


def H_bichar(C, m=4):
    """C-twisted Fourier: H[r,c] = exp(2 pi i (a_r^T C a_c)/m), C int matrix."""
    C = np.asarray(C, dtype=np.int64)
    E = ((X @ C) @ X.T) % m
    return np.exp(2j * np.pi * E / m), E


def H_phased(base_H, alpha, beta):
    """H = diag(e^{i alpha}) base_H diag(e^{i beta})."""
    return np.exp(1j * np.asarray(alpha))[:, None] * np.asarray(base_H) * \
        np.exp(1j * np.asarray(beta))[None, :]


def mat_to_index(mapping):
    """Index vector: H[r,c] = base[mapping_r[r], mapping_c[c]]."""
    return np.asarray(mapping, dtype=np.int64)


def H_permuted_dft(p, q, alpha=None, beta=None, m=256):
    """Monomial orbit of the DFT: H[r,c] = e^{i alpha_r} omega^{p(r) q(c)} e^{i beta_c}."""
    r = np.arange(256, dtype=np.int64)
    E = ((np.asarray(p)[:, None] * np.asarray(q)[None, :]) % m)
    H = np.exp(2j * np.pi * E / m)
    if alpha is not None:
        H = np.exp(1j * np.asarray(alpha))[:, None] * H
    if beta is not None:
        H = H * np.exp(1j * np.asarray(beta))[None, :]
    return H, E


# ------------------------------------------------------------- helpers
def save_candidate(path, H, meta=None):
    """Save Hermitian-free complex H (256x256) plus optional exponent matrix."""
    meta = dict(meta or {})
    np.savez_compressed(path, H=np.asarray(H), meta=np.array([repr(meta)]))
    return path


def load_candidate(path):
    z = np.load(path, allow_pickle=True)
    return z["H"], eval(str(z["meta"][0]))
