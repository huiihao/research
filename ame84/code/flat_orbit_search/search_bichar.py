"""Family 3b: C-twisted Fourier (best 28-good lift) + continuous / 4th-root phases."""
import os
import time
import json
import numpy as np
import torch
torch.set_num_threads(int(os.environ.get("TORCH_THREADS", "5")))
import torch_loss as TL
from ame_core import CUTS, devs_H, loss_of, exact_good_cuts_E

t0 = time.time()
z = np.load("best_bichar_exact_lift.npz", allow_pickle=True)
H0 = z["H"]
C = z["C"]
base_np = np.asarray(H0)
print("base: loss", devs_H(base_np).sum(), "good", int((devs_H(base_np) < 1e-9).sum()),
      flush=True)

results = []


def record(tag, res):
    d = res["devs"]
    entry = dict(tag=tag, loss=float(d.sum()), good9=int((d < 1e-9).sum()),
                 good10=int((d < 1e-10).sum()), maxdev=float(d.max()),
                 alpha=res["alpha"].tolist(), beta=res["beta"].tolist())
    results.append(entry)
    print(f"[{tag}] loss {entry['loss']:.8f} ({256*entry['loss']:.3f}/256) "
          f"good9 {entry['good9']} good10 {entry['good10']} max {entry['maxdev']:.3e} "
          f"[{time.time()-t0:.0f}s]", flush=True)
    return entry


base = torch.tensor(base_np, dtype=torch.complex128)
rng0 = np.random.default_rng(2024)

# 1) small perturbations around the (stationary) 28-good lift
for k, scale in enumerate([0.005, 0.02, 0.05, 0.1]):
    a0 = rng0.normal(0, scale, 256)
    b0 = rng0.normal(0, scale, 256)
    res = TL.optimize_phases(base, a0, b0, steps=400, lr=0.03,
                             print_every=100, seed=10 + k,
                             log=lambda s: print("   ", s, flush=True))
    record(f"perturb{scale}", res)

# 2) random starts (explore the whole phase orbit)
for k in range(6):
    rng = np.random.default_rng(500 + k)
    if k < 3:
        a0 = rng.uniform(0, 2 * np.pi, 256)
        b0 = rng.uniform(0, 2 * np.pi, 256)
        tag = f"unif{k}"
    else:
        a0 = rng.normal(0, 1.0, 256)
        b0 = rng.normal(0, 1.0, 256)
        tag = f"gauss{k}"
    res = TL.optimize_phases(base, a0, b0, steps=400, lr=0.05,
                             print_every=100, seed=100 + k,
                             log=lambda s: print("   ", s, flush=True))
    record(tag, res)

# 3) starts on the 4th-root lattice (then Adam, then round back)
for k in range(4):
    rng = np.random.default_rng(900 + k)
    a0 = (np.pi / 2) * rng.integers(0, 4, 256)
    b0 = (np.pi / 2) * rng.integers(0, 4, 256)
    res = TL.optimize_phases(base, a0, b0, steps=400, lr=0.02,
                             print_every=100, seed=200 + k,
                             log=lambda s: print("   ", s, flush=True))
    tag = f"lattice{k}"
    record(tag, res)
    # round phases to the 4th-root lattice and check exactly
    ar = np.rint(res["alpha"] / (np.pi / 2)).astype(np.int64) % 4
    br = np.rint(res["beta"] / (np.pi / 2)).astype(np.int64) % 4
    Hr = (1j ** ar)[:, None] * base_np * (1j ** br)[None, :]
    # exact exponent matrix: H = i^E, E = E_base + ar + br mod 4
    Ebase = np.rint(np.angle(base_np) / (np.pi / 2)).astype(np.int64) % 4
    Er = (Ebase + ar[:, None] + br[None, :]) % 4
    if np.max(np.abs(Hr - 1j ** Er)) < 1e-8:
        eg = exact_good_cuts_E(Er, 4)
        dvr = devs_H(Hr)
        print(f"[{tag}-rounded] exact good {int(eg.sum())}/35, float good "
              f"{int((dvr < 1e-9).sum())}, loss {dvr.sum():.8e} "
              f"({256*dvr.sum():.6g}/256)", flush=True)
        results.append(dict(tag=tag + "-rounded", loss=float(dvr.sum()),
                            good9=int((dvr < 1e-9).sum()),
                            exact_good=int(eg.sum()),
                            maxdev=float(dvr.max()), rounds=True))
    else:
        print(f"[{tag}-rounded] rounding failed", flush=True)

# best continuous result (float loss; not an exact claim)
best = min(results, key=lambda r: r["loss"])
print("BEST:", json.dumps({k: best[k] for k in best if k not in ("alpha", "beta")}),
      flush=True)
with open("bichar_phase_results.json", "w") as f:
    json.dump(results, f, indent=1)
# rebuild best H and save
if "alpha" in best:
    Hb = (np.exp(1j * np.array(best["alpha"]))[:, None] * base_np *
          np.exp(1j * np.array(best["beta"]))[None, :])
    np.savez_compressed("best_bichar_phase.npz", H=Hb, base=base_np, C=C,
                        alpha=np.array(best["alpha"]), beta=np.array(best["beta"]),
                        devs=devs_H(Hb))
print(f"done bichar phase search in {time.time()-t0:.0f}s", flush=True)
