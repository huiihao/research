"""
Random sweep over McFarland (256,120,56) difference sets.

G = Z_2^4 x K (K a group of order 16).  D = union_i H_i x {a_i} where H_i are the
15 hyperplanes of GF(2)^4 and a_i are the 15 nonidentity elements of K, assigned
by a permutation.  EVERY such assignment gives a (256,120,56) difference set;
different assignments give different Hadamard matrices H = 2N - J, generally
not related by a simultaneous permutation.
"""
import json
import random
import time
import numpy as np
import core
from mcfarland import (hyperplanes_gf2_4, make_G_EK, build_mcfarland_H,
                       K_GROUPS)
from bush_groups import sanity_group


def build_D(planes, elsK, assignment):
    eK = elsK[0]
    nid = [k for k in elsK if k != eK]
    D = set()
    for i, H in enumerate(planes):
        a = nid[assignment[i]]
        for x in H:
            D.add((x, a))
    return D


def main(trials_per_group=100, seed=12345, out='mcfarland_sweep.json'):
    rng = random.Random(seed)
    planes = hyperplanes_gf2_4()
    base = list(range(15))
    results = []
    best_good = -1
    best_total = 1e9
    t0 = time.time()
    for gi, (name, (elsK, mulK, invK)) in enumerate(K_GROUPS.items()):
        assert sanity_group(mulK, invK, elsK), name
        elsG, idxG, mulG, invG = make_G_EK(elsK, mulK, invK)
        e = elsG[0]
        for t in range(trials_per_group):
            assignment = base[:] if t == 0 else rng.sample(base, len(base))
            D = build_D(planes, elsK, assignment)
            H, N = build_mcfarland_H(D, elsG, idxG, mulG, invG)
            if not np.array_equal(H @ H.T, 256 * np.eye(256, dtype=np.int64)):
                raise RuntimeError(f"not Hadamard: {name} trial {t}")
            losses = core.losses_from_H(H)
            vals = np.array([losses[S] for S in core.CUT_REPS])
            good = int(np.sum(vals < core.GOOD_TOL))
            total = float(vals.sum())
            rec = dict(K=name, trial=t, assignment=assignment,
                       good=good, total=total,
                       good_cuts=[list(S) for S in core.CUT_REPS if losses[S] < core.GOOD_TOL])
            results.append(rec)
            if good > best_good:
                best_good = good
                print(f"NEW BEST good={good} K={name} trial={t} total={total:.8f} "
                      f"assignment={assignment}")
            if total < best_total - 1e-12:
                best_total = total
                print(f"NEW LOW TOTAL={total:.8f} (= {total*256:.4f}/256) "
                      f"good={good} K={name} trial={t} assignment={assignment}")
        print(f"[{name}] {trials_per_group} trials done, elapsed {time.time()-t0:.1f}s")
    with open(out, 'w') as f:
        json.dump(results, f, indent=1)
    # summary by K
    print("\nSummary by K (max good, min total, count of 8-good):")
    for name in K_GROUPS:
        rs = [r for r in results if r['K'] == name]
        print(f"  {name:10s} maxgood={max(r['good'] for r in rs)} "
              f"mingood={min(r['good'] for r in rs)} "
              f"mintotal={min(r['total'] for r in rs):.6f} "
              f"maxtotal={max(r['total'] for r in rs):.6f} "
              f"n_good8={sum(1 for r in rs if r['good'] >= 8)}/{len(rs)}")
    print("Overall max good:", max(r['good'] for r in results))
    print("Overall min total:", min(r['total'] for r in results))
    print("Total time:", time.time() - t0)


if __name__ == '__main__':
    main()
