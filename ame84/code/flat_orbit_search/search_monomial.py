"""Family 1: monomial orbit of the 256-DFT, H[r,c] = e^{i a_r} w^{p(r) q(c)} e^{i b_c}.

Stage 1: random/structured permutation sampling (with and without random phases),
         evaluate the exact 35-cut loss for each sample.
Stage 2: Adam on the 512 diagonal phases for the best samples.
Stage 3: greedy transposition local search with warm-started Adam.
"""
import os
import time
import json
import numpy as np
import torch
torch.set_num_threads(int(os.environ.get("TORCH_THREADS", "5")))
import torch_loss as TL
from ame_core import CUTS, devs_H, X

t0 = time.time()
rng = np.random.default_rng(4242)
W = np.exp(2j * np.pi * np.arange(256) / 256.0)


def base_from_perms(p, q):
    E = (np.asarray(p)[:, None] * np.asarray(q)[None, :]) % 256
    return W[E]


def eval_H(H):
    d = devs_H(H)
    return float(d.sum()), int((d < 1e-9).sum()), d


def random_perm():
    return rng.permutation(256)


def affine_perm():
    u = int(rng.choice([u for u in range(256) if u % 2 == 1]))
    v = int(rng.integers(0, 256))
    return (u * np.arange(256) + v) % 256


def digit_affine_perm():
    u = rng.choice([1, 3], 4)
    v = rng.integers(0, 4, 4)
    perm = rng.permutation(4)

    def f(n):
        ds = X[n].copy()
        ds = (u * ds + v) % 4
        ds = ds[perm]
        return int(ds[0] + 4 * ds[1] + 16 * ds[2] + 64 * ds[3])
    return np.array([f(n) for n in range(256)])


def bit_affine_perm():
    while True:
        A = rng.integers(0, 2, (8, 8))
        if int(round(np.linalg.det(A.astype(float)))) % 2 == 1:
            break
    bits = ((np.arange(256)[:, None] >> np.arange(8)[None, :]) & 1)
    out = (bits @ A.T + rng.integers(0, 2, 8)) % 2
    return (out * (1 << np.arange(8))[None, :]).sum(1)


print("stage 1: permutation sampling", flush=True)
samples = []
NS = 900
for s in range(NS):
    kind = s % 6
    if kind == 0:
        p, q, tag = random_perm(), random_perm(), "rand/rand"
    elif kind == 1:
        p, q, tag = affine_perm(), random_perm(), "aff/rand"
    elif kind == 2:
        p, q, tag = random_perm(), affine_perm(), "rand/aff"
    elif kind == 3:
        p, q, tag = bit_affine_perm(), random_perm(), "bit/rand"
    elif kind == 4:
        p, q, tag = random_perm(), bit_affine_perm(), "rand/bit"
    else:
        p, q = digit_affine_perm(), digit_affine_perm()
        tag = "dig/dig"
    B = base_from_perms(p, q)
    phased = (s % 2 == 1)
    if phased:
        a = rng.uniform(0, 2 * np.pi, 256)
        b = rng.uniform(0, 2 * np.pi, 256)
        H = np.exp(1j * a)[:, None] * B * np.exp(1j * b)[None, :]
    else:
        H = B
    loss, ng, d = eval_H(H)
    samples.append(dict(s=s, tag=tag, phased=phased, loss=loss, good=ng,
                        p=p, q=q))
    if s % 100 == 0:
        print(f"  sample {s:4d} ({tag}, phased={phased}) loss {loss:.5f} "
              f"good {ng}  [{time.time()-t0:.0f}s]", flush=True)

samples.sort(key=lambda r: r["loss"])
print("top samples:")
for r in samples[:10]:
    print(f"  s={r['s']} {r['tag']} phased={r['phased']} loss {r['loss']:.6f} "
          f"({256*r['loss']:.2f}/256) good {r['good']}", flush=True)
print(f"good-count distribution: {dict((k, sum(1 for r in samples if r['good']==k)) for k in sorted(set(r['good'] for r in samples)))}",
      flush=True)

# stage 2: Adam phases on the best few
print("stage 2: Adam phases on top samples", flush=True)
results = []
top = samples[:6]
for r in top:
    B = base_from_perms(r["p"], r["q"])
    base_t = torch.tensor(B, dtype=torch.complex128)
    rng2 = np.random.default_rng(7000 + r["s"])
    a0 = rng2.uniform(0, 2 * np.pi, 256)
    b0 = rng2.uniform(0, 2 * np.pi, 256)
    res = TL.optimize_phases(base_t, a0, b0, steps=350, lr=0.05, print_every=175,
                             seed=r["s"], log=lambda s: print("   ", s, flush=True))
    d = res["devs"]
    e = dict(s=r["s"], tag=r["tag"], loss=float(d.sum()),
             good=int((d < 1e-9).sum()), p=r["p"].tolist(), q=r["q"].tolist(),
             alpha=res["alpha"].tolist(), beta=res["beta"].tolist())
    results.append(e)
    print(f"  sample {r['s']} ({r['tag']}) Adam loss {e['loss']:.6f} "
          f"({256*e['loss']:.2f}/256) good {e['good']}", flush=True)

results.sort(key=lambda e: e["loss"])
best = results[0]
print("best after Adam:", best["tag"], best["loss"], best["good"], flush=True)

# stage 3: greedy transpositions with warm-started Adam
print("stage 3: transposition local search", flush=True)
p = np.array(best["p"]); q = np.array(best["q"])
a = np.array(best["alpha"]); b = np.array(best["beta"])
cur = best["loss"]
torch.manual_seed(0)
for round_ in range(2):
    improved = False
    for trial in range(40):
        which = rng.integers(0, 2)
        i, j = rng.integers(0, 256, 2)
        if i == j:
            continue
        pp, qq = p.copy(), q.copy()
        if which == 0:
            pp[i], pp[j] = pp[j], pp[i]
        else:
            qq[i], qq[j] = qq[j], qq[i]
        B = base_from_perms(pp, qq)
        base_t = torch.tensor(B, dtype=torch.complex128)
        res = TL.optimize_phases(base_t, a, b, steps=15, lr=0.01, print_every=10**9,
                                 seed=trial, log=lambda s: None)
        if res["loss"] < cur - 1e-9:
            cur = res["loss"]
            p, q = pp, qq
            a, b = res["alpha"], res["beta"]
            improved = True
            print(f"  round {round_} trial {trial}: new loss {cur:.6f} "
                  f"({256*cur:.2f}/256) good {res['good']}", flush=True)
    if not improved:
        print(f"  round {round_}: no improvement", flush=True)
        break

# final longer refinement
B = base_from_perms(p, q)
base_t = torch.tensor(B, dtype=torch.complex128)
res = TL.optimize_phases(base_t, a, b, steps=500, lr=0.02, print_every=100,
                         seed=999, log=lambda s: print("   ", s, flush=True))
e = dict(tag="final", loss=float(res["devs"].sum()),
         good=int((res["devs"] < 1e-9).sum()), p=p.tolist(), q=q.tolist(),
         alpha=res["alpha"].tolist(), beta=res["beta"].tolist())
results.append(e)
print(f"FINAL monomial: loss {e['loss']:.8f} ({256*e['loss']:.3f}/256) "
      f"good {e['good']}", flush=True)
np.savez_compressed("best_monomial_phase.npz", H=res["H"], base=B, p=p, q=q,
                    alpha=res["alpha"], beta=res["beta"], devs=res["devs"])
with open("monomial_results.json", "w") as f:
    json.dump(dict(samples=[{k: r[k] for k in ("s", "tag", "phased", "loss", "good")}
                            for r in samples], results=results), f, indent=1)
print(f"done monomial search in {time.time()-t0:.0f}s", flush=True)
