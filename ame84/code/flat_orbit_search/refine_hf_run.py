"""Gentle Adam refinement of a Hadamard base from a given phase warm start.

Usage: python refine_hf_run.py <base_name> <direct|matched> <steps> <lr> [tag]
Env: TORCH_THREADS
"""
import sys
import os
import time
import numpy as np
import torch

MY = r"D:\lefttosolve\agents\flat_orbit_search"
sys.path.insert(0, MY)
torch.set_num_threads(int(os.environ.get("TORCH_THREADS", "12")))
import torch_loss as TL
from ame_core import devs_H

name, start, steps, lr = sys.argv[1], sys.argv[2], int(sys.argv[3]), float(sys.argv[4])
tag = sys.argv[5] if len(sys.argv) > 5 else "ref"
pack = np.load(MY + r"\hf_bases_pack.npz")
H = np.asarray(pack[name], dtype=np.complex128)
if start == "direct":
    z = np.load(MY + r"\best_syl_refined.npz")
    a0 = np.asarray(z["alpha"], dtype=np.float64)
    b0 = np.asarray(z["beta"], dtype=np.float64)
else:
    zz = np.load(MY + r"\hf_warm_starts.npz")
    a0 = np.asarray(zz[f"{name}__a"], dtype=np.float64)
    b0 = np.asarray(zz[f"{name}__b"], dtype=np.float64)

H0 = np.exp(1j * a0)[:, None] * H * np.exp(1j * b0)[None, :]
d0 = devs_H(H0)
print(f"{name} [{start}]: start loss {d0.sum():.9f} "
      f"({256*d0.sum():.4f}/256) good {(d0 < 1e-9).sum()}", flush=True)
t0 = time.time()
res = TL.optimize_phases(torch.tensor(H), a0, b0, steps=steps, lr=lr,
                         print_every=max(1, steps // 5), seed=99,
                         log=lambda s: print("   " + s, flush=True))
d = res["devs"]
print(f"{name} [{start}] DONE loss {d.sum():.12f} ({256*d.sum():.9f}/256) "
      f"good {(d < 1e-9).sum()} good10 {(d < 1e-10).sum()} "
      f"max {d.max():.3e} [{time.time()-t0:.0f}s]", flush=True)
fn = MY + rf"\hf_ref_{name}_{start}_{tag}.npz"
np.savez_compressed(fn, H=res["H"], devs=d, alpha=res["alpha"],
                    beta=res["beta"], base_name=name)
print("saved", fn, flush=True)
