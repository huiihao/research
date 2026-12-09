# -*- coding: utf-8 -*-
"""Search for a Z4 graph state on 7 ququarts whose stabilizer group has min weight 4.

A graph state over Z4 is specified by a symmetric matrix Gamma (self-loops allowed).
Its stabilizer group is {(x, Gamma x mod 4) : x in Z4^7}, size 4^7; the weight of a
group element is the number of parties i with (x_i, (Gamma x)_i) != (0,0).
Minimum weight >= 4 means the state is 3-uniform (all 3-party marginals I/64).

The quantum Singleton bound gives min weight <= 4 for n=7, so the target is exactly 4.
Local search over the 28 symmetric entries (values 0..3).
"""
import sys
import time
import numpy as np

N = 7
dim = 4 ** N
X = np.zeros((dim, N), dtype=np.int64)
for v in range(dim):
    t = v
    for i in range(N):
        X[v, i] = t % 4
        t //= 4
X = X[1:]  # nonzero vectors


def stats(G):
    W = (X @ G) % 4
    wt = ((X != 0) | (W != 0)).sum(axis=1)
    mn = int(wt.min())
    viol = int((wt < 4).sum())
    deficit = int(np.maximum(0, 4 - wt).sum())
    return mn, viol, deficit


def score(s):
    mn, viol, deficit = s
    return mn - 1e-3 * viol - 1e-6 * deficit


def main():
    seed = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    steps = int(sys.argv[2]) if len(sys.argv) > 2 else 20000
    rng = np.random.default_rng(seed)
    G = rng.integers(0, 4, size=(N, N))
    G = (G + G.T) % 4  # symmetric, diagonal allowed (diagonal doubled -> 0 or 2)
    s = stats(G)
    best = (score(s), G.copy(), s)
    print(f'[z4g s{seed}] init min {s[0]} viol {s[1]} deficit {s[2]} score {score(s):.4f}',
          flush=True)
    t0 = time.time()
    T0 = 0.5
    for it in range(steps):
        T = T0 * (1 - it / steps) + 1e-3
        i = rng.integers(0, N)
        j = rng.integers(0, N)
        old_i, old_j = G[i, j], G[j, i]
        new = int(rng.integers(0, 4))
        if i == j:
            G[i, i] = new
        else:
            G[i, j] = new
            G[j, i] = new
        s2 = stats(G)
        d = score(s2) - score(s)
        if d >= 0 or rng.random() < np.exp(d / T):
            s = s2
            if score(s) > best[0]:
                best = (score(s), G.copy(), s)
                print(f'[z4g s{seed}] it {it} NEW min {s[0]} viol {s[1]} '
                      f'deficit {s[2]} t {time.time()-t0:.0f}s', flush=True)
        else:
            G[i, j] = old_i
            G[j, i] = old_j
        if s[0] >= 4:
            print(f'[z4g s{seed}] FOUND min 4 at it {it}', flush=True)
            break
    print(f'[z4g s{seed}] DONE best min {best[2][0]} viol {best[2][1]} '
          f'deficit {best[2][2]} t {time.time()-t0:.0f}s', flush=True)
    print('G =', best[1].tolist(), flush=True)
    np.save(f'D:/lefttosolve/oma-research/z4graph_s{seed}.npy', best[1])


if __name__ == '__main__':
    main()
