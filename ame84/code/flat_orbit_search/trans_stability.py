"""Stability of the 32/35 Sylvester-phase state under row/column transpositions.

For each selected transposition pair (p,q):  the initial orbit point is
H'[r,c] = H*[p[r],q[c]] (base S[p[r],q[c]], phases alpha*[p[r]], beta*[q[c]]).
We then run gentle Adam on the 512 phases and record whether the 32/35, 9/256
baseline is recovered, beaten, or lost.

Usage: python trans_stability.py <n_random> <n_best> <steps> <lr> <tag>
"""
import sys
import os
import time
import numpy as np
import torch

MY = r"D:\lefttosolve\agents\flat_orbit_search"
sys.path.insert(0, MY)
torch.set_num_threads(int(os.environ.get("TORCH_THREADS", "10")))
import torch_loss as TL
from ame_core import devs_H
from scipy.linalg import hadamard

n_rand = int(sys.argv[1]) if len(sys.argv) > 1 else 10
n_best = int(sys.argv[2]) if len(sys.argv) > 2 else 10
steps = int(sys.argv[3]) if len(sys.argv) > 3 else 150
lr = float(sys.argv[4]) if len(sys.argv) > 4 else 0.01
tag = sys.argv[5] if len(sys.argv) > 5 else "t"

z = np.load(MY + r"\best_syl_refined.npz")
Hstar = np.asarray(z["H"], dtype=np.complex128)
ALPHA = np.asarray(z["alpha"]); BETA = np.asarray(z["beta"])
S = hadamard(256).astype(np.complex128)
SAMPLE = np.load(MY + r"\syl_perm_samples.npz")

sel = np.where(SAMPLE["kinds"] == "trans")[0]
order = sel[np.argsort(SAMPLE["loss"][sel])]
rng = np.random.default_rng(777)
best_idx = list(order[:n_best])
rand_idx = list(rng.choice(sel, size=min(n_rand, len(sel)), replace=False))
idx_list = [(int(i), "best") for i in best_idx] + [(int(i), "rand") for i in rand_idx]

results = []
for t, (si, why) in enumerate(idx_list):
    p = SAMPLE["P"][si].astype(np.int64)
    q = SAMPLE["Q"][si].astype(np.int64)
    B = S[np.ix_(p, q)]
    a0 = ALPHA[p].copy(); b0 = BETA[q].copy()
    H0 = np.exp(1j * a0)[:, None] * B * np.exp(1j * b0)[None, :]
    d0 = devs_H(H0)
    t0 = time.time()
    res = TL.optimize_phases(torch.tensor(B), a0, b0, steps=steps, lr=lr,
                             print_every=max(1, steps // 3), seed=t,
                             log=lambda s: print("    " + s, flush=True))
    d = res["devs"]
    e = dict(idx=si, why=why, p=p.tolist(), q=q.tolist(),
             start_loss=float(d0.sum()), start_good=int((d0 < 1e-9).sum()),
             loss=float(d.sum()), good=int((d < 1e-9).sum()),
             good10=int((d < 1e-10).sum()), maxdev=float(d.max()),
             alpha=res["alpha"].tolist(), beta=res["beta"].tolist(),
             elapsed=time.time() - t0)
    results.append(e)
    print(f"[{t:2d}|{why}] start {256*e['start_loss']:.3f}/256 g{e['start_good']}"
          f" -> end {256*e['loss']:.4f}/256 g{e['good']} g10 {e['good10']} "
          f"max {e['maxdev']:.2e} [{e['elapsed']:.0f}s]", flush=True)
    if e["good"] >= 32 or e["loss"] < 9 / 256:
        fn = MY + rf"\syl_perm_state_g{e['good']}_loss{256*e['loss']:.3f}_{tag}{t}.npz"
        np.savez_compressed(fn, H=res["H"], devs=d, P=p, Q=q,
                            alpha=res["alpha"], beta=res["beta"])
        print("  SAVED", fn, flush=True)

results.sort(key=lambda r: r["loss"])
print("\nbest after phase re-optimization:")
for r in results[:8]:
    print(f"  {r['why']:4s} loss {256*r['loss']:.4f}/256 good {r['good']} "
          f"start {256*r['start_loss']:.3f}/256")
with open(MY + rf"\trans_stability_{tag}.json", "w") as f:
    import json
    json.dump(results, f, indent=1)
print("done", flush=True)
