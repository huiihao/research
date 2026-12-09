"""Hill-climbing search for a Z4 graph state on 7 ququarts whose full stabilizer
group (size 4^7) has minimum nonidentity weight >= 4 (a 3-uniform / [[7,0,4]]_4
stabilizer state).  Graph states cover the free type Z4^7 up to local Clifford.
"""
import random
import sys
import json
from cws_graph_search import min_weight, random_gamma


def hill_climb(restarts, steps, rng):
    best_overall = 0
    best_G = None
    for r in range(restarts):
        G = random_gamma(rng)
        mw, _ = min_weight(G)
        cur = mw
        T = 1.0
        for s in range(steps):
            i = rng.randrange(7)
            j = rng.randrange(7)
            if i == j:
                continue
            old = int(G[i, j])
            new = rng.choice([v for v in range(4) if v != old])
            G[i, j] = new
            G[j, i] = new
            mw, _ = min_weight(G)
            if mw >= cur or rng.random() < pow(2.718, (mw - cur) / max(T, 1e-3)) * 0.01:
                cur = mw
            else:
                G[i, j] = old
                G[j, i] = old
            if cur > best_overall:
                best_overall = cur
                best_G = G.copy()
                print(f"restart {r} step {s}: new best min weight {cur}", flush=True)
                print(G.tolist(), flush=True)
                if cur >= 4:
                    return cur, best_G
            T *= 0.999
        if r % 10 == 0:
            print(f"restart {r}: best so far {best_overall}", flush=True)
    return best_overall, best_G


if __name__ == '__main__':
    restarts = int(sys.argv[1]) if len(sys.argv) > 1 else 50
    steps = int(sys.argv[2]) if len(sys.argv) > 2 else 1000
    rng = random.Random(20261203)
    best, G = hill_climb(restarts, steps, rng)
    print("FINAL best", best)
    if G is not None:
        print(G.tolist())
    with open('../results/graph_hillclimb.json', 'w') as f:
        json.dump({'best': best, 'Gamma': G.tolist() if G is not None else None}, f)
