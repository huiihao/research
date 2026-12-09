"""Analyse the 28-good / loss-10/256 phase-optimized bichar candidate.

1. print the actual deviations and the distance of the optimized phases to the
   4th-root (pi/2) lattice;
2. round the phases to that lattice, rebuild H, check whether the state is a
   Butson BH(256,4) matrix, and run the exact integer histogram criterion;
3. greedy / annealed discrete local search over the 512 Z4 row/col phases.
"""
import os
import sys
import time
import numpy as np

from ame_core import (CUTS, COMPS, devs_H, exponent_from_H, exact_good_cuts_E)

LUT = np.array([1.0 + 0j, 1j, -1.0 + 0j, -1j])
path = sys.argv[1] if len(sys.argv) > 1 else "bichar_perturb0005.npz"
z = np.load(path, allow_pickle=True)
H = z["H"]
alpha = z["alpha"]
beta = z["beta"]
base = z["base"]
dv = devs_H(H)
print(f"candidate: loss {dv.sum():.15f} = {256*dv.sum():.9f}/256")
print("devs > 1e-12:")
for i, d in enumerate(dv):
    if d > 1e-12:
        print(f"  {CUTS[i]}: {d:.15e}  x256 = {d*256:.12f}")
print("good<1e-10:", int((dv < 1e-10).sum()), "  max:", dv.max())

# distance of phases to the pi/2 lattice
for nm, ph in [("alpha", alpha), ("beta", beta)]:
    r = ph / (np.pi / 2)
    frac = np.abs(r - np.rint(r))
    print(f"{nm}: max lattice distance {frac.max():.3e}, rms {np.sqrt((frac**2).mean()):.3e}")

# build the rounded 4th-root state
Ebase = np.rint(np.angle(base) / (np.pi / 2)).astype(np.int64) % 4
ar = np.rint(alpha / (np.pi / 2)).astype(np.int64) % 4
br = np.rint(beta / (np.pi / 2)).astype(np.int64) % 4
Er = (Ebase + ar[:, None] + br[None, :]) % 4
Hr = LUT[Er]
print(f"\nrounded state: max |H - Hr| = {np.max(np.abs(H - Hr)):.3e}")
dvr = devs_H(Hr)
print(f"rounded loss {dvr.sum():.15f} = {256*dvr.sum():.9f}/256, "
      f"good<1e-10 {int((dvr < 1e-10).sum())}")
eg = exact_good_cuts_E(Er, 4)
print(f"exact histogram good cuts: {int(eg.sum())}/35; float/exact agree: "
      f"{np.array_equal(eg, dvr < 1e-9)}")
print("rounded devs >1e-12:")
for i, d in enumerate(dvr):
    if d > 1e-12:
        print(f"  {CUTS[i]}: {d:.15e}  x256 = {d*256:.12f}")
np.savez_compressed("bichar_28good_10over256.npz", H=Hr, H_cont=H, E=Er,
                    devs=dvr, alpha=alpha, beta=beta)

# ---- discrete local search over Z4 phases ----
if "--search" not in sys.argv:
    sys.exit(0)
budget = float(os.environ.get("SEARCH_BUDGET", "420"))
E = Er.copy()
cur = float(devs_H(LUT[E]).sum())
best_E = E.copy()
best = cur
print(f"\ndiscrete local search from loss {cur:.9f} ({256*cur:.6f}/256), "
      f"budget {budget:.0f}s")
rng = np.random.default_rng(7)
t0 = time.time()
neval = 0
while time.time() - t0 < budget:
    v = int(rng.integers(0, 512))
    delta = int(rng.choice([1, 3]))
    E2 = E.copy()
    if v < 256:
        E2[v, :] = (E2[v, :] + delta) % 4
    else:
        E2[:, v - 256] = (E2[:, v - 256] + delta) % 4
    l2 = float(devs_H(LUT[E2]).sum())
    neval += 1
    temp = 0.002 * max(0.0, 1.0 - (time.time() - t0) / budget)
    if l2 < cur - 1e-15 or (temp > 0 and rng.random() < np.exp(-(l2 - cur) / temp)):
        E = E2
        cur = l2
        if l2 < best - 1e-15:
            best = l2
            best_E = E2.copy()
            gg = int((devs_H(LUT[E2]) < 1e-9).sum())
            print(f"  t={time.time()-t0:5.0f}s eval {neval:5d}: loss {best:.9f} "
                  f"({256*best:.6f}/256) good {gg}  [{v} +{delta}]", flush=True)
print(f"search done: evals {neval}, best loss {best:.9f} "
      f"({256*best:.6f}/256)")
dvb = devs_H(LUT[best_E])
egb = exact_good_cuts_E(best_E, 4)
print(f"best discrete: exact good {int(egb.sum())}/35, float good "
      f"{int((dvb < 1e-9).sum())}, devs {np.array2string(dvb, precision=6)}")
np.savez_compressed("bichar_discrete_best.npz", H=LUT[best_E], E=best_E,
                    devs=dvb)
