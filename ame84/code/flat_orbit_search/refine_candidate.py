"""Continue Adam from the 28-good / 10-over-256 candidate to test convergence."""
import os
import time
import numpy as np
import torch
torch.set_num_threads(int(os.environ.get("TORCH_THREADS", "3")))
import torch_loss as TL
from ame_core import devs_H

z = np.load("bichar_perturb0005.npz")
H0 = z["H"]; alpha0 = z["alpha"]; beta0 = z["beta"]; base = z["base"]
bt = torch.tensor(base, dtype=torch.complex128)
t0 = time.time()
res = TL.optimize_phases(bt, alpha0, beta0, steps=800, lr=0.005,
                         print_every=100, seed=321,
                         log=lambda s: print(s, flush=True))
dv = devs_H(res["H"])
print(f"refined loss {dv.sum():.17f} = {256*dv.sum():.12f}/256")
print("devs >1e-13:")
for i, d in enumerate(dv):
    if d > 1e-13:
        print(f"  {i}: {d:.15e}   x256 {d*256:.12f}  minus nearby fraction:")
print("good<1e-10:", int((dv < 1e-10).sum()))
np.savez_compressed("bichar_refined.npz", H=res["H"], devs=dv,
                    alpha=res["alpha"], beta=res["beta"], base=base)
print(f"elapsed {time.time()-t0:.0f}s")
