"""Family 2: Sylvester H_2^{otimes 8} with row/column phases, Adam restarts."""
import os
import time
import json
import numpy as np
import torch
torch.set_num_threads(int(os.environ.get("TORCH_THREADS", "5")))
import torch_loss as TL
from ame_core import H_sylvester, devs_H

t0 = time.time()
Hs = H_sylvester().astype(np.complex128)
base_np = Hs
d0 = devs_H(base_np)
print(f"Sylvester base: loss {d0.sum():.6f} ({256*d0.sum():.2f}/256) "
      f"good {(d0 < 1e-9).sum()}/35", flush=True)
base = torch.tensor(base_np, dtype=torch.complex128)
results = []


def record(tag, res):
    d = res["devs"]
    e = dict(tag=tag, loss=float(d.sum()), good9=int((d < 1e-9).sum()),
             good10=int((d < 1e-10).sum()), maxdev=float(d.max()),
             alpha=res["alpha"].tolist(), beta=res["beta"].tolist())
    results.append(e)
    print(f"[{tag}] loss {e['loss']:.8f} ({256*e['loss']:.3f}/256) good9 "
          f"{e['good9']} good10 {e['good10']} max {e['maxdev']:.3e} "
          f"[{time.time()-t0:.0f}s]", flush=True)


configs = []
for k in range(8):
    configs.append((f"unif{k}", "uniform", 0.0, 300 + k))
for k in range(2):
    configs.append((f"gauss{k}", "gauss", 1.0, 400 + k))
for k in range(2):
    configs.append((f"small{k}", "gauss", 0.1, 500 + k))

for tag, kind, scale, seed in configs:
    rng = np.random.default_rng(seed)
    if kind == "uniform":
        a0 = rng.uniform(0, 2 * np.pi, 256)
        b0 = rng.uniform(0, 2 * np.pi, 256)
    else:
        a0 = rng.normal(0, scale, 256)
        b0 = rng.normal(0, scale, 256)
    res = TL.optimize_phases(base, a0, b0, steps=300, lr=0.05,
                             print_every=150, seed=seed,
                             log=lambda s: print("   ", s, flush=True))
    record(tag, res)

best = min(results, key=lambda r: r["loss"])
print("best before refinement:", json.dumps({k: best[k] for k in best
      if k not in ("alpha", "beta")}), flush=True)
# refine the best for another 700 steps
a0 = np.array(best["alpha"]); b0 = np.array(best["beta"])
res = TL.optimize_phases(base, a0, b0, steps=700, lr=0.02, print_every=100,
                         seed=777, log=lambda s: print("   ", s, flush=True))
record("refined", res)
best = min(results, key=lambda r: r["loss"])
print("BEST:", json.dumps({k: best[k] for k in best
      if k not in ("alpha", "beta")}), flush=True)
Hb = (np.exp(1j * np.array(best["alpha"]))[:, None] * base_np *
      np.exp(1j * np.array(best["beta"]))[None, :])
np.savez_compressed("best_syl_phase.npz", H=Hb, base=base_np,
                    alpha=np.array(best["alpha"]), beta=np.array(best["beta"]),
                    devs=devs_H(Hb))
with open("syl_phase_results.json", "w") as f:
    json.dump(results, f, indent=1)
print(f"done syl search in {time.time()-t0:.0f}s", flush=True)
