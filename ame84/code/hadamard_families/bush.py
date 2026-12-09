"""
Bush-type Hadamard matrices of order 256.

Kharaghani's construction (H(4n) => Bush-type of order 16n^2):
  Let K be a normalized Hadamard matrix of order m = 4n (m = 16 for order 256),
  with rows r_0,...,r_{m-1}, r_0 = all ones.
  Let C_k = r_k^T r_k  (m x m rank-one +-1 matrix), k = 0..m-1.
  Define the block-circulant m x m array of m x m blocks by
      H[(i,a),(j,b)] = C_{(j-i) mod m}[a,b] = K[(j-i) mod m, a] * K[(j-i) mod m, b].
  Then:
    - diagonal blocks (j-i=0) are C_0 = J_m (since r_0 = all ones),
    - off-diagonal blocks C_k (k != 0) have zero row and column sums
      (rows of K other than r_0 are orthogonal to r_0),
    - H is Hadamard of order m^2 = 16 n^2 = 4u^2 with u = 2n.
  For order 256: m = 16, n = 4, u = 8.
"""
import numpy as np
import core


def normalize_first_row(K):
    """Return a Hadamard matrix equivalent to K with row 0 = all +1."""
    K = np.array(K, dtype=np.int64)
    m = K.shape[0]
    if K[0].sum() < 0:
        K[0] = -K[0]
    # flip columns to make row 0 all +1 (does not change row 0 sum constraints)
    signs = K[0].copy()
    K = K * signs[None, :]
    assert np.all(K[0] == 1)
    return K


def kharaghani_bush(K, row_order=None):
    """
    K: normalized Hadamard matrix of order m (multiple of 4); row 0 must be all ones.
    row_order: optional permutation of range(1,m) giving the order of the nonconstant
               rows r_1..r_{m-1} used for shifts 1..m-1.
    Returns (H, info) with H integer order m^2.
    """
    K = np.asarray(K, dtype=np.int64)
    m = K.shape[0]
    assert K.shape == (m, m)
    assert np.array_equal(K @ K.T, m * np.eye(m, dtype=np.int64)), "K not Hadamard"
    assert np.all(K[0] == 1), "row 0 must be all +1"
    if row_order is None:
        row_order = list(range(1, m))
    else:
        row_order = [int(x) for x in row_order]
        assert sorted(row_order) == list(range(1, m))
    perm = [0] + row_order
    rows = [K[p] for p in perm]
    H = np.zeros((m * m, m * m), dtype=np.int64)
    for i in range(m):
        for j in range(m):
            r = rows[(j - i) % m]
            H[i * m:(i + 1) * m, j * m:(j + 1) * m] = np.outer(r, r)
    info = dict(m=m, order=m * m, row_order=perm)
    return H, info


def check_bush(H, m):
    """Verify the Bush-type axioms and Hadamard property exactly."""
    n = m * m
    assert H.shape == (n, n)
    diag_ok = True
    offdiag_ok = True
    for i in range(m):
        for j in range(m):
            B = H[i * m:(i + 1) * m, j * m:(j + 1) * m]
            if i == j:
                diag_ok &= bool(np.all(B == 1))
            else:
                offdiag_ok &= bool(np.all(B.sum(axis=0) == 0) and np.all(B.sum(axis=1) == 0))
    had_ok = bool(np.array_equal(H @ H.T, n * np.eye(n, dtype=np.int64)))
    return dict(diag_blocks_J=diag_ok, offdiag_zero_sums=offdiag_ok,
                hadamard_exact=had_ok,
                residual=float(np.max(np.abs(H @ H.T - n * np.eye(n)))))


if __name__ == '__main__':
    K16 = normalize_first_row(core.sylvester_hadamard(16))
    H, info = kharaghani_bush(K16)
    print("Bush m=16 order=256 (K = Sylvester H16, natural row order)")
    print(" checks:", check_bush(H, 16))
    core.summarize(H, "Bush(K=H16 Sylvester, natural)")
