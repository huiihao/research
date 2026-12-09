"""Run the 512-phase D1*H_base*D2 optimization on Hadamard bases from
D:/lefttosolve/agents/hadamard_families (packed in hf_bases_pack.npz).

Starts: warm start from the 32/35 Sylvester phases (best_syl_refined.npz)
plus random-phase starts.  A conditional polish follows when a start reaches
>=28 good cuts or total < 15/256.  Any state with >=32 good cuts is saved.

Usage: python search_hf_phase.py <tag> name1,name2,...
Env: TORCH_THREADS, WARM_STEPS, RAND_STEPS, POLISH_STEPS
"""
import sys
import os
import time
import json
import numpy as np
import torch

MY = r"D:\lefttosolve\agents\flat_orbit_search"
HF = r"D:\lefttosolve\agents\hadamard_families"
sys.path.insert(0, MY)
sys.path.insert(0, HF)

torch.set_num_threads(int(os.environ.get("TORCH_THREADS", "6")))
import torch_loss as TL
from ame_core import devs_H, CUTS

TAG = sys.argv[1]
NAMES = sys.argv[2].split(",")
WARM_STEPS = int(os.environ.get("WARM_STEPS", "250"))
RAND_STEPS = int(os.environ.get("RAND_STEPS", "250"))
POLISH_STEPS = int(os.environ.get("POLISH_STEPS", "250"))
GOOD_TOL = 1e-9

pack = np.load(os.path.join(MY, "hf_bases_pack.npz"))
z = np.load(os.path.join(MY, "best_syl_refined.npz"))
A_SYL = np.asarray(z["alpha"], dtype=np.float64)
B_SYL = np.asarray(z["beta"], dtype=np.float64)

results = []
best_states = {}


def evaluate(H):
    d = devs_H(H)
    return float(d.sum()), int((d < GOOD_TOL).sum()), d


def log(msg):
    print(msg, flush=True)


def run_one(name, H, a0, b0, steps, lr, tag, seed):
    base = torch.tensor(H, dtype=torch.complex128)
    # evaluate the start exactly
    H0 = np.exp(1j * np.asarray(a0))[:, None] * H * np.exp(1j * np.asarray(b0))[None, :]
    loss0, good0, _ = evaluate(H0)
    log(f"  [{name}|{tag}] start loss {loss0:.6f} ({256*loss0:.3f}/256) "
        f"good {good0}")
    t0 = time.time()
    res = TL.optimize_phases(base, a0, b0, steps=steps, lr=lr,
                             print_every=max(1, steps // 3), seed=seed,
                             log=lambda s: log("     " + s))
    d = res["devs"]
    good = int((d < GOOD_TOL).sum())
    e = dict(base=name, tag=tag, steps=steps, lr=lr, loss=float(d.sum()),
             good=good, good10=int((d < 1e-10).sum()),
             maxdev=float(d.max()),
             start_loss=loss0, start_good=good0,
             alpha=res["alpha"].tolist(), beta=res["beta"].tolist(),
             elapsed=time.time() - t0)
    results.append(e)
    log(f"  [{name}|{tag}] end loss {e['loss']:.9f} "
        f"({256*e['loss']:.4f}/256) good {good} good10 {e['good10']} "
        f"max {e['maxdev']:.3e} [{e['elapsed']:.0f}s]")
    return e, res


for name in NAMES:
    H = np.asarray(pack[name], dtype=np.complex128)
    d0 = devs_H(H)
    log(f"=== {name}: bare loss {d0.sum():.6f} ({256*d0.sum():.3f}/256) "
        f"good {(d0 < GOOD_TOL).sum()} ===")
    starts = [("warm", A_SYL, B_SYL, WARM_STEPS, 0.02)]
    for k in range(2):
        rng = np.random.default_rng(1000 + k)
        a0 = rng.uniform(0, 2 * np.pi, 256)
        b0 = rng.uniform(0, 2 * np.pi, 256)
        starts.append((f"rand{k}", a0, b0, RAND_STEPS, 0.02))
    best = None
    best_res = None
    for tag, a0, b0, steps, lr in starts:
        if steps <= 0:
            # only evaluate the start (controls)
            H0 = (np.exp(1j * np.asarray(a0))[:, None] * H *
                  np.exp(1j * np.asarray(b0))[None, :])
            loss0, good0, dvec = evaluate(H0)
            e = dict(base=name, tag=tag, steps=0, lr=0.0, loss=loss0,
                     good=good0, good10=int((dvec < 1e-10).sum()),
                     maxdev=float(dvec.max()), start_loss=loss0,
                     start_good=good0, alpha=np.asarray(a0).tolist(),
                     beta=np.asarray(b0).tolist(), elapsed=0.0)
            results.append(e)
            log(f"  [{name}|{tag}] (no opt) loss {loss0:.9f} "
                f"({256*loss0:.4f}/256) good {good0}")
            if best is None or loss0 < best["loss"]:
                best, best_res = e, (H0, dvec)
        else:
            e, res = run_one(name, H, a0, b0, steps, lr, tag, seed=hash(tag) % 10000)
            if best is None or e["loss"] < best["loss"]:
                best, best_res = e, (res["H"], res["devs"])
    # conditional polish
    if (best["good"] >= 28 or best["loss"] < 0.06) and POLISH_STEPS > 0:
        e, res = run_one(name, H, np.array(best["alpha"]), np.array(best["beta"]),
                         POLISH_STEPS, 0.005, "polish", seed=777)
        if e["loss"] < best["loss"]:
            best, best_res = e, (res["H"], res["devs"])
    # save
    Hbest, dbest = best_res
    if best["good"] >= 32:
        fn = os.path.join(MY, f"hf_state_{name}_good{best['good']}_"
                              f"loss{256*best['loss']:.3f}.npz")
        np.savez_compressed(fn, H=Hbest, devs=dbest, base_name=name,
                            alpha=np.array(best["alpha"]),
                            beta=np.array(best["beta"]))
        log(f"  SAVED {fn}")
    log(f"=== {name}: BEST loss {best['loss']:.9f} "
        f"({256*best['loss']:.4f}/256) good {best['good']} ===")

with open(os.path.join(MY, f"hf_phase_{TAG}.json"), "w") as f:
    json.dump(results, f, indent=1)
log(f"worker {TAG} done at {time.strftime('%H:%M:%S')}")
