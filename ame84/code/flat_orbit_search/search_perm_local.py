"""Discrete simulated-annealing search on the monomial orbit of Sylvester.

State: (p, q, alpha, beta) with H[r,c] = e^{i alpha_r} S[p[r],q[c]] e^{i beta_c}.
Proposal: swap two entries of p (with alpha) or of q (with beta), then run a short
Adam on the phases.  Accept by SA.  Track the best loss / good-cut count.
Baseline: identity permutations give 32/35 good, total 9/256.
Usage: python search_perm_local.py <seconds> <short_steps> <lr> <T0> <tag>
"""
import sys
import os
import time
import json
import numpy as np
import torch

MY = r"D:\lefttosolve\agents\flat_orbit_search"
sys.path.insert(0, MY)
torch.set_num_threads(int(os.environ.get("TORCH_THREADS", "6")))
import torch_loss as TL
from ame_core import devs_H
from scipy.linalg import hadamard

budget = float(sys.argv[1]) if len(sys.argv) > 1 else 600
K = int(sys.argv[2]) if len(sys.argv) > 2 else 50
lr = float(sys.argv[3]) if len(sys.argv) > 3 else 0.01
T0 = float(sys.argv[4]) if len(sys.argv) > 4 else 0.002
tag = sys.argv[5] if len(sys.argv) > 5 else "sa"

S = hadamard(256).astype(np.complex128)
z = np.load(MY + r"\best_syl_refined.npz")
A = np.asarray(z["alpha"]); B = np.asarray(z["beta"])
Hstar = np.asarray(z["H"], dtype=np.complex128)
ID = np.arange(256)

p = ID.copy(); q = ID.copy()
a = A.copy(); b = B.copy()
cur_loss, cur_good, _ = float(devs_H(Hstar).sum()), 32, None
best = dict(loss=cur_loss, good=cur_good, p=p.copy(), q=q.copy(),
            a=a.copy(), b=b.copy(), H=Hstar.copy())
rng = np.random.default_rng(2027)
t0 = time.time()
T = T0
n_prop = n_acc = 0
log = []

while time.time() - t0 < budget:
    which = int(rng.integers(0, 2))
    i, j = rng.choice(256, 2, replace=False)
    p2, q2 = p.copy(), q.copy()
    a2, b2 = a.copy(), b.copy()
    if which == 0:
        p2[i], p2[j] = p2[j], p2[i]
        a2[i], a2[j] = a2[j], a2[i]
    else:
        q2[i], q2[j] = q2[j], q2[i]
        b2[i], b2[j] = b2[j], b2[i]
    B2 = S[np.ix_(p2, q2)]
    res = TL.optimize_phases(torch.tensor(B2), a2, b2, steps=K, lr=lr,
                             print_every=K + 1, seed=n_prop,
                             log=lambda s: None)
    l2 = res["loss"]
    d2 = res["devs"]
    n_prop += 1
    delta = l2 - cur_loss
    accept = delta < -1e-12
    if not accept and T > 0:
        accept = rng.random() < np.exp(-delta / T)
    if accept:
        n_acc += 1
        p, q = p2, q2
        a, b = res["alpha"], res["beta"]
        cur_loss = l2
        g2 = int((d2 < 1e-9).sum())
        better = (l2 < best["loss"] - 1e-12) or (g2 > best["good"])
        if better:
            best = dict(loss=l2, good=g2, p=p.copy(), q=q.copy(),
                        a=a.copy(), b=b.copy(), H=np.asarray(res["H"]))
            print(f"prop {n_prop:4d}: NEW BEST loss {l2:.9f} "
                  f"({256*l2:.4f}/256) good {g2} acc {n_acc} "
                  f"T {T:.4f} [{time.time()-t0:.0f}s]", flush=True)
    T *= 0.9995
    if n_prop % 20 == 0:
        print(f"prop {n_prop:4d}: cur {256*cur_loss:.3f}/256 acc {n_acc} "
              f"best {256*best['loss']:.4f}/256 g{best['good']} "
              f"T {T:.5f} [{time.time()-t0:.0f}s]", flush=True)
    log.append(dict(prop=n_prop, cur=cur_loss, accept=bool(accept),
                    best=best["loss"], best_good=best["good"]))

print(f"\nSA done: proposals {n_prop}, accepted {n_acc}, best loss "
      f"{best['loss']:.9f} ({256*best['loss']:.6f}/256) good {best['good']}",
      flush=True)
fn = MY + rf"\syl_perm_SA_{tag}_best.npz"
np.savez_compressed(fn, H=best["H"], P=best["p"], Q=best["q"],
                    alpha=best["a"], beta=best["b"], loss=best["loss"],
                    good=best["good"])
print("saved", fn, flush=True)
with open(MY + rf"\syl_perm_SA_{tag}.json", "w") as f:
    json.dump(log, f)
