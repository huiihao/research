"""Continue Adam from the 32-near-good Sylvester phase state."""
import os
import time
import numpy as np
import torch
torch.set_num_threads(int(os.environ.get("TORCH_THREADS", "5")))
import torch_loss as TL
from ame_core import CUTS, devs_H

z = np.load("best_syl_phase.npz")
H0 = z["H"]; alpha0 = z["alpha"]; beta0 = z["beta"]; base = z["base"]
bt = torch.tensor(base, dtype=torch.complex128)
dv0 = devs_H(H0)
print(f"start loss {dv0.sum():.12f} ({256*dv0.sum():.9f}/256) "
      f"good9 {(dv0 < 1e-9).sum()} good10 {(dv0 < 1e-10).sum()}", flush=True)
t0 = time.time()
res = TL.optimize_phases(bt, alpha0, beta0, steps=250, lr=0.01,
                         print_every=100, seed=55,
                         log=lambda s: print(s, flush=True))
dv = res["devs"]
print(f"refined loss {dv.sum():.15f} ({256*dv.sum():.12f}/256) good9 "
      f"{(dv < 1e-9).sum()} good10 {(dv < 1e-10).sum()} good12 "
      f"{(dv < 1e-12).sum()} max {dv.max():.6e}", flush=True)
s = np.sort(dv)[::-1]
print("sorted devs:", np.array2string(s, precision=6), flush=True)
np.savez_compressed("best_syl_refined.npz", H=res["H"], devs=dv,
                    alpha=res["alpha"], beta=res["beta"], base=base)
print(f"elapsed {time.time()-t0:.0f}s", flush=True)
