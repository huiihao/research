"""Enumerate the pure bichar family H[r,c] = i^{a_r^T C a_c} with C in GL(4,Z4).

For any lift with det(C) odd the matrix is a Hadamard.  The exact good-cut
pattern depends only on C mod 2, so enumerate all 20160 invertible 4x4
matrices over F2, count good cuts combinatorially, then screen lifts mod 4
(entries +2*random bit) of the best classes by the deviation on their bad cuts.
"""
import itertools
import time
import numpy as np
from ame_core import CUTS, COMPS, H_bichar, devs_H

t0 = time.time()
ALL = np.arange(1 << 16, dtype=np.int64)
bits = ((ALL[:, None] >> np.arange(16)[None, :]) & 1).reshape(-1, 4, 4).astype(np.int8)
det = np.rint(np.linalg.det(bits.astype(np.float64))).astype(np.int64) % 2
mats = bits[det == 1]
print(f"invertible 4x4 over F2: {len(mats)} (expect 20160), {time.time()-t0:.1f}s")

# precompute for each cut the row/col index sets in the criterion
CUT_INFO = []
for S, comp in zip(CUTS, COMPS):
    k = sum(1 for i in S if i < 4)
    if k in (0, 4):
        CUT_INFO.append(("bi",))
    elif k == 2:
        R = [i for i in S if i < 4]
        T = [p - 4 for p in S if p >= 4]
        Rc = [i for i in range(4) if i not in R]
        Tc = [j for j in range(4) if j not in T]
        CUT_INFO.append(("k2", R, T, Rc, Tc))
    else:
        S1 = S if k == 1 else comp
        i0 = [i for i in S1 if i < 4][0]
        T = [p - 4 for p in S1 if p >= 4]
        j0 = [j for j in range(4) if j not in T][0]
        rows = [i for i in range(4) if i != i0]
        cols = [j for j in range(4) if j != j0]
        CUT_INFO.append(("k1", i0, j0, rows, cols))


def det2_vec(A):
    return (A[:, 0, 0] * A[:, 1, 1] - A[:, 0, 1] * A[:, 1, 0]) % 2


def good_matrix(mats):
    """(M,4,4) binary -> (M,35) good indicators."""
    M = mats.shape[0]
    good = np.zeros((M, len(CUTS)), dtype=bool)
    for i, info in enumerate(CUT_INFO):
        if info[0] == "bi":
            good[:, i] = True
        elif info[0] == "k2":
            _, R, T, Rc, Tc = info
            A = mats[:, Rc][:, :, T]
            B = mats[:, R][:, :, Tc]
            good[:, i] = (det2_vec(A) == 1) & (det2_vec(B) == 1)
        else:
            _, i0, j0, rows, cols = info
            minor = mats[:, rows][:, :, cols].astype(np.float64)
            md = np.rint(np.linalg.det(minor)).astype(np.int64) % 2
            good[:, i] = (mats[:, i0, j0] == 1) & (md == 1)
    return good


t0 = time.time()
good = good_matrix(mats)
counts = good.sum(axis=1)
print(f"good-count distribution: {time.time()-t0:.1f}s")
vals, cnts = np.unique(counts, return_counts=True)
for v, c in zip(vals, cnts):
    print(f"  good={v:2d}: {c:6d} classes")
print("max good cuts:", counts.max())

best = np.where(counts == counts.max())[0]
print(f"classes at max: {len(best)}")
# canonicalise up to row/col permutations (party relabelling) for the printout
seen = set()
reps = []
for bi in best:
    C = mats[bi]
    key = min(tuple((C[np.ix_(p, q)]).ravel()) for p in itertools.permutations(range(4))
              for q in itertools.permutations(range(4)))
    if key not in seen:
        seen.add(key)
        reps.append(C.copy())
print(f"inequivalent under party relabelling: {len(reps)}")
for C in reps[:20]:
    print("  C=", C.tolist())

# bad-cut index sets per class
def devs_H_subset(H, idxs):
    """Deviations for a subset of cuts only (fast screening)."""
    from ame_core import NEG, D, NPARTY
    A = np.asarray(H).reshape((D,) * NPARTY) / 256.0
    out = np.empty(len(idxs))
    for k, i in enumerate(idxs):
        S = CUTS[i]
        comp = COMPS[i]
        M = A.transpose(list(S) + list(comp)).reshape(NEG, NEG)
        R = M @ M.conj().T - np.eye(NEG) / NEG
        out[k] = float(np.vdot(R, R).real)
    return out


print("\n--- lift screening for max-good classes ---")
rng = np.random.default_rng(12345)
N_LIFT = 300
results = []
for ci, C2 in enumerate(reps[:30]):
    gvec = good_matrix(C2[None, :, :])[0]
    bad = np.where(~gvec)[0]
    best_l = None
    for t in range(N_LIFT):
        R = rng.integers(0, 2, (4, 4))
        C = (C2.astype(np.int64) + 2 * R) % 4
        H, _ = H_bichar(C)
        dv = devs_H_subset(H, bad)
        s = float(dv.sum())
        if best_l is None or s < best_l[0]:
            best_l = (s, C.copy(), dv.copy())
    results.append((best_l[0], C2.copy(), best_l[1], best_l[2], bad))
    print(f"[{ci}] C2={C2.tolist()} bad={list(bad)} best bad-sumdev "
          f"{best_l[0]:.6f} = {256*best_l[0]:.2f}/256  C_best={best_l[1].tolist()}",
          flush=True)

results.sort(key=lambda r: r[0])
s, C2, Cb, dv, bad = results[0]
Hbest, Ebest = H_bichar(Cb)
dvfull = devs_H(Hbest)
print(f"\nBEST bichar lift: sumdev {dvfull.sum():.6f} = {256*dvfull.sum():.2f}/256, "
      f"good {int((dvfull < 1e-9).sum())}/35")
print("C =", Cb.tolist())
np.savez_compressed("best_bichar_lift.npz", H=Hbest, C=Cb, devs=dvfull,
                    E=Ebest, cuts=np.array(CUTS))
print(f"total {time.time()-t0:.1f}s")
