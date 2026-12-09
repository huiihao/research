"""Exhaustive optimisation of the Z4 lift C = C2 + 2R for the J+I bichar class.

For a pure bichar state H = i^{a^T C b} (C invertible mod 4) a bad cut S has
off-diagonal entries rho_{x,x'} = i^{const}/256 exactly for row differences
delta in ker_Z4(M_S), where M_S is a 4x4 matrix over Z4 (complement parties x
S parties).  Hence dev_S = (#ker-1)/256.  Bad cuts stay bad for every lift
(the good/bad pattern depends only on C mod 2) but the kernel size does not.
Minimum possible total loss = 7/256 (one kernel vector per bad cut).
"""
import itertools
import time
import numpy as np
from ame_core import CUTS, COMPS, H_bichar, devs_H

C2 = np.ones((4, 4), dtype=np.int64) - np.eye(4, dtype=np.int64)
BAD = [4, 7, 9, 16, 20, 27, 34]
print("bad cuts:", [CUTS[i] for i in BAD])

# selector matrices: M_S[a,b] = coefficient of S-party b in the equation
# for complement party a.  Each is a 4x4 matrix linear in C.
SEL = []
for i in BAD:
    S = CUTS[i]
    comp = COMPS[i]
    sel = np.zeros((4, 4), dtype=np.int64)  # values: C index pair encoded +1
    code = np.full((4, 4), -1, dtype=np.int64)
    for a, q in enumerate(comp):
        for b, p in enumerate(S):
            if q < 4 and p >= 4:
                code[a, b] = q * 4 + (p - 4)
            elif q >= 4 and p < 4:
                code[a, b] = p * 4 + (q - 4)
    SEL.append(code)
print("selector codes:")
for i, code in zip(BAD, SEL):
    print(CUTS[i], code.tolist())

V = np.array(list(itertools.product(range(4), repeat=4)), dtype=np.int64)  # (256,4)


def kernel_counts(C_batch):
    """C_batch (B,4,4) ints mod 4 -> (B,) kernel sizes sum over BAD cuts,
    and array (B,7) per-cut kernel sizes."""
    B = C_batch.shape[0]
    out = np.zeros((B, len(BAD)), dtype=np.int64)
    for k, code in enumerate(SEL):
        mask = code >= 0
        r_idx = code // 4
        c_idx = code % 4
        M = np.zeros((B, 4, 4), dtype=np.int64)
        # gather C[r_idx, c_idx] where mask
        vals = C_batch[:, r_idx[mask], c_idx[mask]]  # (B, nnz)
        M[:, mask] = vals
        MV = np.einsum('bij,vj->bvi', M, V) % 4
        out[:, k] = (MV == 0).all(axis=-1).sum(axis=-1)
    return out


t0 = time.time()
# all lifts R in {0,1}^{4x4}
ALL = np.arange(1 << 16, dtype=np.int64)
Rbits = ((ALL[:, None] >> np.arange(16)[None, :]) & 1).reshape(-1, 4, 4)
C_batch = (C2[None, :, :] + 2 * Rbits) % 4
counts = kernel_counts(C_batch)          # (65536,7)
badcounts = counts - 1
tot = badcounts.sum(axis=1)
print(f"evaluated {len(C_batch)} lifts in {time.time()-t0:.1f}s")
print("min total #bad delta:", tot.min(), "= loss", tot.min() / 256,
      f"({tot.min()}/256)")
best = np.where(tot == tot.min())[0]
print(f"lifts attaining min: {len(best)}")
print("per-cut kernel sizes of best:", counts[best[0]])
Cb = C_batch[best[0]]
print("C_best =", Cb.tolist())

# verify against direct metric for the best lift and a random lift
for tag, C in [("best", Cb), ("random", C_batch[np.random.default_rng(0).integers(len(C_batch))])]:
    H, E = H_bichar(C)
    dv = devs_H(H)
    pred = np.zeros(35)
    cc = kernel_counts(C[None])[0]
    for k, i in enumerate(BAD):
        pred[i] = (cc[k] - 1) / 256
    print(f"{tag} lift: direct devs bad-sum {dv.sum():.8f}, predicted "
          f"{pred.sum():.8f}, max abs err {np.max(np.abs(dv-pred)):.2e}, "
          f"good {(dv < 1e-9).sum()}")
    if tag == "best":
        np.savez_compressed("best_bichar_exact_lift.npz", H=H, C=C, devs=dv, E=E)
print(f"total {time.time()-t0:.1f}s")
