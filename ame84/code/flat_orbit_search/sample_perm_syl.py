"""Sample the monomial orbit H = P_sigma H* Q of the 32/35 Sylvester-phase state.

H*[r,c] = e^{i alpha*_r} S[r,c] e^{i beta*_c} is the 32/35, 9/256 state.
For permutations p,q the state  H'[r,c] = H*[p[r], q[c]]  is exactly the
monomial-orbit point with base S[p[r],q[c]] and phases alpha*[p[r]], beta*[q[c]].
We evaluate the 35-cut loss of H' for many permutation samples, including
party permutations (local unitaries; must preserve 32/35 and 9/256 as a control).
"""
import sys
import time
import numpy as np
from scipy.linalg import hadamard

MY = r"D:\lefttosolve\agents\flat_orbit_search"
sys.path.insert(0, MY)
from ame_core import devs_H

rng = np.random.default_rng(20261202)
z = np.load(MY + r"\best_syl_refined.npz")
Hstar = np.asarray(z["H"], dtype=np.complex128)
ALPHA = np.asarray(z["alpha"])
BETA = np.asarray(z["beta"])
S = hadamard(256).astype(np.complex128)
# sanity: Hstar = D1 S D2
Hcheck = np.exp(1j * ALPHA)[:, None] * S * np.exp(1j * BETA)[None, :]
print("Hstar reconstruction residual:", np.max(np.abs(Hcheck - Hstar)), flush=True)


def ev(p, q):
    Hp = Hstar[np.ix_(p, q)]
    d = devs_H(Hp)
    return float(d.sum()), int((d < 1e-9).sum()), d


ID = np.arange(256)


def party_perm(rng):
    """Permutation of the 256 row indices induced by permuting the four
    ququart digits and (optionally) permuting each digit's 4 values."""
    axes = rng.permutation(4)
    out = np.empty(256, dtype=np.int64)
    for r in range(256):
        dig = [(r >> (2 * (3 - k))) & 3 for k in range(4)]
        dig = [dig[k] for k in axes]
        out[r] = (dig[0] << 6) | (dig[1] << 4) | (dig[2] << 2) | dig[3]
    return out


def digit_affine_perm(rng):
    u = rng.choice([1, 3], 4)
    v = rng.integers(0, 4, 4)
    axes = rng.permutation(4)
    out = np.empty(256, dtype=np.int64)
    for r in range(256):
        dig = np.array([(r >> (2 * (3 - k))) & 3 for k in range(4)])
        dig = (u * dig + v) % 4
        dig = dig[axes]
        out[r] = int((dig[0] << 6) | (dig[1] << 4) | (dig[2] << 2) | dig[3])
    return out


def transposition(rng):
    p = ID.copy()
    i, j = rng.choice(256, 2, replace=False)
    p[i], p[j] = p[j], p[i]
    return p


results = []
t0 = time.time()

# controls: party permutations (local unitaries, must preserve 32/35)
ctrl = []
for _ in range(20):
    p = party_perm(rng); q = party_perm(rng)
    s, g, _ = ev(p, q)
    ctrl.append((s, g))
print(f"party-permutation controls: loss in [{min(s for s,_ in ctrl):.6f},"
      f"{max(s for s,_ in ctrl):.6f}], good counts {sorted(set(g for _,g in ctrl))}",
      flush=True)

# digit-affine controls (per-party basis permutations; must preserve)
ctrl2 = []
for _ in range(20):
    p = digit_affine_perm(rng); q = digit_affine_perm(rng)
    s, g, _ = ev(p, q)
    ctrl2.append((s, g))
print(f"digit-affine controls: loss in [{min(s for s,_ in ctrl2):.6f},"
      f"{max(s for s,_ in ctrl2):.6f}], good counts {sorted(set(g for _,g in ctrl2))}",
      flush=True)

# 1) single row transposition + single column transposition
for _ in range(1200):
    p = transposition(rng); q = transposition(rng)
    s, g, d = ev(p, q)
    results.append(dict(kind="trans", p=p.copy(), q=q.copy(), loss=s, good=g))

# 2) full random permutations
for _ in range(300):
    p = rng.permutation(256); q = rng.permutation(256)
    s, g, d = ev(p, q)
    results.append(dict(kind="rand", p=p.copy(), q=q.copy(), loss=s, good=g))

# 3) one random full permutation, one transposition
for _ in range(150):
    p = rng.permutation(256); q = transposition(rng)
    s, g, d = ev(p, q)
    results.append(dict(kind="mixed", p=p.copy(), q=q.copy(), loss=s, good=g))

print(f"sampled {len(results)} permutations in {time.time()-t0:.0f}s", flush=True)
for kind in ["trans", "rand", "mixed"]:
    rs = [r for r in results if r["kind"] == kind]
    print(f"  {kind:5s}: n={len(rs)} good distribution "
          f"{dict((k, sum(1 for r in rs if r['good']==k)) for k in sorted(set(r['good'] for r in rs)))}"
          f"  min loss {min(r['loss'] for r in rs):.6f} "
          f"({256*min(r['loss'] for r in rs):.3f}/256)", flush=True)

best_loss = sorted(results, key=lambda r: r["loss"])[:10]
best_good = sorted(results, key=lambda r: (-r["good"], r["loss"]))[:10]
print("\nbest by initial loss:")
for r in best_loss:
    print(f"  {r['kind']:5s} loss {r['loss']:.6f} ({256*r['loss']:.3f}/256) "
          f"good {r['good']}")
print("best by good count:")
for r in best_good:
    print(f"  {r['kind']:5s} good {r['good']} loss {r['loss']:.6f} "
          f"({256*r['loss']:.3f}/256)")

# save all results (permutations as int arrays) and the top candidates
np.savez_compressed(MY + r"\syl_perm_samples.npz",
                    kinds=np.array([r["kind"] for r in results]),
                    P=np.stack([r["p"] for r in results]),
                    Q=np.stack([r["q"] for r in results]),
                    loss=np.array([r["loss"] for r in results]),
                    good=np.array([r["good"] for r in results]))
top = []
seen = set()
for r in sorted(results, key=lambda r: r["loss"]):
    key = (r["p"].tobytes(), r["q"].tobytes())
    if key in seen:
        continue
    seen.add(key)
    top.append(r)
    if len(top) >= 24:
        break
Htop = [Hstar[np.ix_(r["p"], r["q"])] for r in top]
np.savez_compressed(MY + r"\syl_perm_top.npz",
                    hs=np.stack(Htop),
                    P=np.stack([r["p"] for r in top]),
                    Q=np.stack([r["q"] for r in top]),
                    loss=np.array([r["loss"] for r in top]),
                    good=np.array([r["good"] for r in top]))
print(f"\nsaved top {len(top)} candidates; total {time.time()-t0:.0f}s", flush=True)
