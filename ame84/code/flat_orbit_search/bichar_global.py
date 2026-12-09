"""Global search over the whole pure bichar family H = i^{a^T C b}, C in GL(4,Z4).

Exact loss identity: dev_S = (|ker_{Z4}(M_S)| - 1)/256, where M_S is the 4x4
matrix over Z4 expressing the mixed coefficients between S and S^c.  Good cuts
are exactly those with trivial kernel; for the J+I mod-2 class at most 28 cuts
can be good, but other classes have more bad cuts with potentially smaller
kernels.  This script searches random invertible C (det odd) and reports the
minimum total loss and the good-cut count.
"""
import itertools
import time
import numpy as np
from ame_core import CUTS, COMPS

NEG = 256
V = np.array(list(itertools.product(range(4), repeat=4)), dtype=np.int16)  # (256,4)
MASK = V != 0

# selector codes for all 35 cuts
CODES = []
for S, comp in zip(CUTS, COMPS):
    code = np.full((4, 4), -1, dtype=np.int64)
    for a, q in enumerate(comp):
        for b, p in enumerate(S):
            if q < 4 and p >= 4:
                code[a, b] = q * 4 + (p - 4)
            elif q >= 4 and p < 4:
                code[a, b] = p * 4 + (q - 4)
    CODES.append(code)
CODES = np.array(CODES)                      # (35,4,4)
RMASK = CODES // 4
CMASK = CODES % 4
MASKCO = CODES >= 0


def kernel_counts(C_batch):
    """C_batch (B,4,4) int -> (B,35) kernel sizes over Z4."""
    B = C_batch.shape[0]
    M = np.zeros((B, 35, 4, 4), dtype=np.int16)
    vals = C_batch[:, RMASK[MASKCO], CMASK[MASKCO]]      # (B, nnz)
    M[:, MASKCO] = vals
    out = np.zeros((B, 35), dtype=np.int16)
    for v in V:
        mv = np.einsum('bsij,j->bsi', M, v, optimize=True) % 4
        out += (mv == 0).all(axis=-1)
    return out


def process(C_batch, keep=5):
    kc = kernel_counts(C_batch)                 # (B,35)
    loss = (kc.sum(axis=1) - 35) / 256.0
    good = (kc == 1).sum(axis=1)
    idx = np.argsort(loss)[:keep]
    return loss, good, kc, idx


t0 = time.time()
rng = np.random.default_rng(2026)
best = []
BATCH = 400
NSAMP = 40000

# 1) uniform random invertible matrices over Z4
got = 0
while got < NSAMP:
    cand = rng.integers(0, 4, (4 * BATCH, 4, 4)).astype(np.int64)
    det = np.rint(np.linalg.det(cand.astype(float))).astype(np.int64) % 2
    cand = cand[det == 1]
    if len(cand) == 0:
        continue
    cand = cand[:BATCH]
    loss, good, kc, idx = process(cand, keep=3)
    for j in idx:
        best.append((float(loss[j]), int(good[j]), cand[j].copy(), kc[j].copy()))
    got += len(cand)
    if len(best) > 200:
        best.sort(key=lambda t: t[0])
        best = best[:50]
    if got % 20000 < BATCH:
        best.sort(key=lambda t: t[0])
        print(f"  sampled {got}, current best loss {best[0][0]:.6f} "
              f"({256*best[0][0]:.3f}/256) good {best[0][1]} "
              f"[{time.time()-t0:.0f}s]", flush=True)

# 2) all mod-2 classes with random lifts (class diversity)
ALL = np.arange(1 << 16, dtype=np.int64)
bits = ((ALL[:, None] >> np.arange(16)[None, :]) & 1).reshape(-1, 4, 4)
det2 = np.rint(np.linalg.det(bits.astype(float))).astype(np.int64) % 2
mats2 = bits[det2 == 1]
print("mod-2 classes:", len(mats2), flush=True)
NL = 4
for rep in range(NL):
    perm = rng.permutation(len(mats2))
    for start in range(0, len(mats2), BATCH):
        sel = perm[start:start + BATCH]
        C2 = mats2[sel].astype(np.int64)
        R = rng.integers(0, 2, C2.shape).astype(np.int64)
        Cb = (C2 + 2 * R) % 4
        loss, good, kc, idx = process(Cb, keep=2)
        for j in idx:
            best.append((float(loss[j]), int(good[j]), Cb[j].copy(), kc[j].copy()))
    best.sort(key=lambda t: t[0])
    best = best[:50]
    print(f"  class pass {rep+1}/{NL}: best loss {best[0][0]:.6f} "
          f"({256*best[0][0]:.3f}/256) good {best[0][1]}  [{time.time()-t0:.0f}s]",
          flush=True)

best.sort(key=lambda t: t[0])
print("\nTOP 10 pure-bichar states (exact kernel loss):")
for loss, good, C, kc in best[:10]:
    print(f"  loss {loss:.8f} ({256*loss:.4f}/256) good {good} kernels {kc.tolist()}")
loss, good, C, kc = best[0]
print("\nBEST C =", C.tolist())
# direct metric cross-check
from ame_core import H_bichar, devs_H
H, E = H_bichar(C)
dv = devs_H(H)
print(f"direct: loss {dv.sum():.8f}, predicted {loss:.8f}, good {(dv < 1e-9).sum()}, "
      f"max dev {dv.max():.8f}")
np.savez_compressed("best_bichar_global.npz", H=H, C=C, devs=dv, E=E, kernels=kc)
print(f"done in {time.time()-t0:.0f}s")
