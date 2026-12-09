"""Weighted-loss Adam: emphasise the few bad cuts of the 32-good Sylvester state.

Stage A (weights w on the bad cuts, 1 elsewhere) tries to move the defect;
stage B restores uniform weights and re-optimises.
Usage: python optimize_weighted.py input.npz out.npz [w] [stepsA] [stepsB]
"""
import os
import sys
import time
import numpy as np
import torch
torch.set_num_threads(int(os.environ.get("TORCH_THREADS", "5")))
import torch_loss as TL
from ame_core import CUTS, devs_H

inp = sys.argv[1] if len(sys.argv) > 1 else "best_syl_refined.npz"
out = sys.argv[2] if len(sys.argv) > 2 else "best_syl_weighted.npz"
w_bad = float(sys.argv[3]) if len(sys.argv) > 3 else 20.0
stepsA = int(sys.argv[4]) if len(sys.argv) > 4 else 500
stepsB = int(sys.argv[5]) if len(sys.argv) > 5 else 500

z = np.load(inp)
base = z["base"]; alpha = z["alpha"]; beta = z["beta"]
bt = torch.tensor(base, dtype=torch.complex128)
dv0 = devs_H(np.asarray(z["H"]))
bad = np.where(dv0 > 1e-9)[0]
print(f"input {inp}: loss {dv0.sum():.9f} ({256*dv0.sum():.6f}/256); "
      f"bad cuts {[ (int(i), CUTS[i]) for i in bad ]}", flush=True)
w = torch.ones(35, dtype=torch.float64)
for i in bad:
    w[i] = w_bad

a = torch.tensor(alpha, dtype=torch.float64, requires_grad=True)
b = torch.tensor(beta, dtype=torch.float64, requires_grad=True)
t0 = time.time()
for stage, steps, lr in [("A-weighted", stepsA, 0.01), ("B-uniform", stepsB, 0.01)]:
    opt = torch.optim.Adam([a, b], lr=lr)
    for it in range(1, steps + 1):
        opt.zero_grad()
        H = TL.H_diag_phases(bt, a, b)
        devs = TL.devs_from_H(H)
        if stage.startswith("A"):
            loss = (w * devs).sum()
        else:
            loss = devs.sum()
        loss.backward()
        opt.step()
        if it % 100 == 0:
            with torch.no_grad():
                dvv = devs.detach().numpy()
            print(f"  {stage} it {it:4d}: weighted {float(loss):.8f} "
                  f"total {dvv.sum():.8f} ({256*dvv.sum():.4f}/256) "
                  f"good9 {(dvv < 1e-9).sum()} badmax {dvv.max():.3e}",
                  flush=True)
    # report after stage
    with torch.no_grad():
        dvv = TL.devs_from_H(TL.H_diag_phases(bt, a, b)).numpy()
    print(f"  end {stage}: total {dvv.sum():.9f} ({256*dvv.sum():.6f}/256) "
          f"good9 {(dvv < 1e-9).sum()} baddevs "
          f"{[(int(i), float(dvv[i])) for i in np.argsort(dvv)[::-1][:5]]}",
          flush=True)

H = TL.H_diag_phases(bt, a, b).detach().numpy()
dv = devs_H(H)
np.savez_compressed(out, H=H, devs=dv, alpha=a.detach().numpy(),
                    beta=b.detach().numpy(), base=base)
print(f"saved {out}: loss {dv.sum():.12f} ({256*dv.sum():.9f}/256) good9 "
      f"{(dv < 1e-9).sum()} good10 {(dv < 1e-10).sum()} elapsed "
      f"{time.time()-t0:.0f}s", flush=True)
