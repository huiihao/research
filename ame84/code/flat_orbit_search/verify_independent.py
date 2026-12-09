"""Independent from-scratch verification of a flat 256x256 candidate.

Deliberately does NOT reuse ame_core's reshape/transpose machinery.  The 256x256
matrix M_S of a cut is assembled from explicit 8-party digit tables, with the
state convention  T[a0..a7] = H[r,c]/256,  r = sum_i a_i 4^i,
c = sum_j b_j 4^j  (parties 0..3 row digits, 4..7 column digits; little-endian).
For Butson-type candidates the exact histogram criterion is re-implemented from
the character sum  sum_i zeta_m^{Delta E_i} = 0  (m a power of two).

Usage:  python verify_independent.py candidate.npz
Keys used: H (256x256 complex), optional E (integer exponents, m=256 by default)
or E4 (integer exponents mod 4).
"""
import sys
import itertools
import numpy as np

D, NP, NEG = 4, 8, 256
CUTS = []
for S in itertools.combinations(range(NP), 4):
    comp = tuple(sorted(set(range(NP)) - set(S)))
    if comp not in CUTS:
        CUTS.append(S)

ALL_DIG = np.array([[(n >> (2 * k)) & 3 for k in range(4)] for n in range(256)],
                   dtype=np.int64)


def cut_indices(S, comp):
    """Explicit (256,256) row/col flat indices for the cut S."""
    r_idx = np.empty((NEG, NEG), dtype=np.int64)
    c_idx = np.empty((NEG, NEG), dtype=np.int64)
    # row spec i carries the digits of the parties in S;
    # col spec j carries the digits of the parties in S^c.
    for k, p in enumerate(S):
        dr = ALL_DIG[:, k][:, None]                      # depends on row index
        if p < 4:
            r_idx += dr * (4 ** p)
        else:
            c_idx += dr * (4 ** (p - 4))
    for k, p in enumerate(comp):
        dc = ALL_DIG[:, k][None, :]                      # depends on col index
        if p < 4:
            r_idx += dc * (4 ** p)
        else:
            c_idx += dc * (4 ** (p - 4))
    return r_idx, c_idx


CUT_IDX = [(S, comp) + cut_indices(S, comp) for S in CUTS
           for comp in [[p for p in range(NP) if p not in S]]]


def explicit_M(H, S):
    for (S2, comp, r_idx, c_idx) in CUT_IDX:
        if S2 == S:
            return H[r_idx, c_idx] / 256.0
    raise KeyError(S)


def exact_good_exponent(E, m, tol=0):
    """Independent histogram test.  For each cut and row pair the counts n_j of
    Delta E mod m must satisfy n_j = n_{j+m/2} (m a power of two)."""
    E = np.asarray(E, dtype=np.int64) % m
    half = m // 2
    good = []
    for (S, comp, r_idx, c_idx) in CUT_IDX:
        ME = E[r_idx, c_idx]
        ok = True
        for r in range(NEG - 1):
            Dm = (ME[r + 1:, :] - ME[r, :][None, :]) % m     # (255-r, 256)
            # histogram per row pair
            off = np.arange(Dm.shape[0], dtype=np.int64)[:, None] * m
            counts = np.bincount((Dm + off).ravel(),
                                 minlength=Dm.shape[0] * m).reshape(Dm.shape[0], m)
            if not np.array_equal(counts[:, :half], counts[:, half:]):
                ok = False
                break
        good.append(bool(ok))
    return good


def main():
    path = sys.argv[1]
    z = np.load(path, allow_pickle=True)
    H = z["H"]
    print(f"candidate {path}: shape {H.shape}, dtype {H.dtype}")
    mags = np.abs(H)
    print(f"  |H| range [{mags.min():.15f}, {mags.max():.15f}]")
    G = H @ H.conj().T
    print(f"  ||H H^dag - 256 I||_max = {np.max(np.abs(G - 256*np.eye(256))):.3e}")
    devs = []
    for (S, comp, r_idx, c_idx) in CUT_IDX:
        M = H[r_idx, c_idx] / 256.0
        R = M @ M.conj().T - np.eye(NEG) / NEG
        devs.append(float(np.vdot(R, R).real))
    devs = np.array(devs)
    print(f"  explicit 35-cut loss = {devs.sum():.12e} "
          f"({256*devs.sum():.6f}/256)")
    print(f"  good (<1e-9): {int((devs < 1e-9).sum())}/35, "
          f"good (<1e-10): {int((devs < 1e-10).sum())}/35, "
          f"max dev {devs.max():.3e}")
    for i, d in enumerate(devs):
        if d > 1e-12:
            print(f"    bad {CUTS[i]}: {d:.6e}")
    if "E4" in z.files:
        E, m = z["E4"], 4
    elif "E" in z.files:
        E = z["E"]
        m = None
        for m_try in (256, 4, 2, 8, 16, 32, 64, 128):
            if np.max(np.abs(H - np.exp(2j * np.pi * (E % m_try) / m_try))) < 1e-7:
                m = m_try
                break
        if m is None:
            print("  (exponent key E does not reproduce H; skipping exact check)")
    else:
        E = None
    if E is not None:
        print(f"  independent exact histogram check (m={m})...")
        eg = exact_good_exponent(np.asarray(E), m)
        print(f"  exactly good cuts: {sum(eg)}/35")
        print(f"  exact/float agreement: "
              f"{np.array_equal(np.array(eg), devs < 1e-9)}")
    return devs


if __name__ == "__main__":
    main()
