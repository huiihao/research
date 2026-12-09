"""Deterministic reproduction of the first bichar phase run (perturb0.005).

search_bichar.py used rng0 = default_rng(2024); the first two normal(0,0.005)
draws are alpha0,beta0, then Adam(lr=0.03) for 400 steps.  This script
reproduces that trajectory exactly and saves the candidate immediately.
"""
import os
import time
import numpy as np
import torch
torch.set_num_threads(int(os.environ.get("TORCH_THREADS", "3")))
import torch_loss as TL
from ame_core import devs_H

z = np.load("best_bichar_exact_lift.npz", allow_pickle=True)
H0 = z["H"]
base = torch.tensor(H0, dtype=torch.complex128)
rng0 = np.random.default_rng(2024)
a0 = rng0.normal(0, 0.005, 256)
b0 = rng0.normal(0, 0.005, 256)
t0 = time.time()
res = TL.optimize_phases(base, a0, b0, steps=400, lr=0.03, print_every=100,
                         seed=10, log=lambda s: print(s, flush=True))
H = res["H"]
dv = devs_H(H)
print(f"final loss {dv.sum():.12f} = {256*dv.sum():.9f}/256, good9 "
      f"{(dv < 1e-9).sum()}, good10 {(dv < 1e-10).sum()}, max {dv.max():.6e}")
print("devs:", np.array2string(dv, precision=3))
np.savez_compressed("bichar_perturb0005.npz", H=H, base=H0, devs=dv,
                    alpha=res["alpha"], beta=res["beta"])
# phase structure diagnostics
a = res["alpha"]
b = res["beta"]
for nm, ph in [("alpha", a), ("beta", b)]:
    r = np.angle(np.exp(1j * ph)) / (np.pi / 2)
    frac = np.abs(r - np.rint(r))
    print(f"{nm}: max distance to pi/2 lattice {frac.max():.3e}, "
          f"median {np.median(frac):.3e}, unique phases {len(np.unique(np.round(ph,10)))}")
print(f"elapsed {time.time()-t0:.0f}s")
