"""Sample monomial-orbit points at small permutation depth from the 32/35 state.

H'[r,c] = H*[p[r],q[c]] where p,q are products of k random transpositions.
Cheap evaluation (no phase optimization) to see whether small-depth permutations
can lower the total loss below the 9/256 baseline.
"""
import sys
import time
import numpy as np
from scipy.linalg import hadamard

MY = r"D:\lefttosolve\agents\flat_orbit_search"
sys.path.insert(0, MY)
from ame_core import devs_H

rng = np.random.default_rng(31415)
z = np.load(MY + r"\best_syl_refined.npz")
Hstar = np.asarray(z["H"], dtype=np.complex128)
ID = np.arange(256)
KMAX = 10
NS = 250
t0 = time.time()
summary = {}
best = []
for k in range(1, KMAX + 1):
    losses = []
    goods = []
    for _ in range(NS):
        p = ID.copy(); q = ID.copy()
        for _ in range(k):
            i, j = rng.choice(256, 2, replace=False)
            p[i], p[j] = p[j], p[i]
        for _ in range(k):
            i, j = rng.choice(256, 2, replace=False)
            q[i], q[j] = q[j], q[i]
        Hp = Hstar[np.ix_(p, q)]
        d = devs_H(Hp)
        losses.append(d.sum())
        g = int((d < 1e-9).sum())
        goods.append(g)
        if g >= 2 or d.sum() < 9 / 256:
            best.append((float(d.sum()), g, p.copy(), q.copy()))
    losses = np.array(losses)
    summary[k] = (losses.min(), np.median(losses), max(goods),
                  int((losses < 9 / 256).sum()))
    print(f"depth k={k:2d}: min {256*losses.min():.4f}/256 "
          f"median {256*np.median(losses):.3f}/256 maxgood {max(goods)} "
          f"count<9/256: {(losses < 9/256).sum()}/{NS} "
          f"[{time.time()-t0:.0f}s]", flush=True)

print(f"\ninteresting finds: {len(best)}")
best.sort(key=lambda t: t[0])
for s, g, p, q in best[:10]:
    print(f"  loss {256*s:.4f}/256 good {g}")
if best:
    np.savez_compressed(MY + r"\syl_perm_depth_best.npz",
                        P=np.stack([b[2] for b in best[:20]]),
                        Q=np.stack([b[3] for b in best[:20]]),
                        loss=np.array([b[0] for b in best[:20]]),
                        good=np.array([b[1] for b in best[:20]]))
print("done", flush=True)
