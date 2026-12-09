# -*- coding: utf-8 -*-
"""Exhaustive combinations of the 24 single-party 2-torsion Z4-Weyl passers.

State = alpha_0 |G> + sum_{l=1..k} alpha_l W_l|G>, with W_l in {X^2, Z^2, X^2 Z^2}
on one party.  Optimize the complex coefficients on the 35-cut loss for every
combination of k words; k=2 gives L=3 branches, k=3 gives L=4.

Usage: python -X utf8 z4_union_exhaust.py K [MAXCOMB]
"""
import sys
import time
import numpy as np
import torch
from itertools import combinations

torch.set_default_dtype(torch.float64)
torch.set_num_threads(2)
subs = []
for S in combinations(range(8), 4):
    if tuple(sorted(set(range(8)) - set(S))) not in subs:
        subs.append(S)
I256 = torch.eye(256, dtype=torch.complex128) / 256

X = np.array([[1 if (a + 1) % 4 == b else 0 for b in range(4)] for a in range(4)],
             dtype=complex)
Z = np.diag([1, 1j, -1, -1j]).astype(complex)
Mloc = {(a, b): np.linalg.matrix_power(X, a) @ np.linalg.matrix_power(Z, b)
        for a in range(4) for b in range(4)}
psi0 = np.load('D:/lefttosolve/oma-research/site_gf4_graph34.npy').reshape((4,) * 8).astype(complex)
psi0 /= np.linalg.norm(psi0)


def apply_local(T, M, p):
    perm = [p] + [i for i in range(8) if i != p]
    inv = np.argsort(perm)
    Y = M @ T.permute(*perm).reshape(4, -1)
    return Y.reshape((4,) * 8).permute(*inv)


def word_state(p, a, b):
    return apply_local(torch.tensor(psi0), torch.tensor(Mloc[(a, b)]), p)


passers = []
for p in range(8):
    for (a, b) in [(2, 0), (0, 2), (2, 2)]:
        passers.append((p, a, b))
BR = [torch.tensor(psi0.reshape(-1))] + [word_state(p, a, b).reshape(-1)
                                         for (p, a, b) in passers]
print('branches', len(BR), flush=True)


def devs(psi):
    psi = psi / psi.norm()
    T = psi.reshape((4,) * 8)
    out = []
    for S in subs:
        c = [k for k in range(8) if k not in S]
        M = T.permute(*S, *c).reshape(256, 256)
        rho = M @ M.conj().T
        out.append(((rho - I256).conj() * (rho - I256)).sum().real)
    return torch.stack(out)


def run(words, starts=2, iters=15):
    idx = [0] + [1 + passers.index(w) for w in words]
    L = len(idx)
    phis = [BR[i] for i in idx]
    best = (1e9, None)
    rng = np.random.default_rng(0)
    for st in range(starts):
        p0 = rng.standard_normal(2 * L) / np.sqrt(2 * L)
        p = torch.tensor(p0, requires_grad=True)
        opt = torch.optim.LBFGS([p], lr=0.5, max_iter=iters, history_size=15,
                                tolerance_grad=1e-12, tolerance_change=1e-14,
                                line_search_fn='strong_wolfe')
        state = {'b': 1e9, 'd': None}

        def closure():
            opt.zero_grad()
            al = p[:L] + 1j * p[L:]
            psi = sum(al[l] * phis[l] for l in range(L))
            d = devs(psi)
            loss = d.sum()
            loss.backward()
            with torch.no_grad():
                v = float(d.sum())
                if v < state['b']:
                    state['b'] = v
                    state['d'] = d.detach().numpy().copy()
            return loss

        opt.step(closure)
        if state['b'] < best[0]:
            best = (state['b'], state['d'])
    return best


def main():
    k = int(sys.argv[1])
    maxcomb = int(sys.argv[2]) if len(sys.argv) > 2 else 10 ** 9
    combos = list(combinations(passers, k))[:maxcomb]
    print(f'k={k} combos={len(combos)}', flush=True)
    t0 = time.time()
    best = (1e9, None, None)
    hist = {}
    for ci, words in enumerate(combos):
        b = run(words)
        key = round(b[0] * 256, 3)
        hist[key] = hist.get(key, 0) + 1
        if b[0] < best[0]:
            best = (b[0], words, b[1])
        if ci % 25 == 0:
            print(f'  {ci}/{len(combos)} best {best[0]*256:.4f}/256 '
                  f'good {int((best[2]<1e-9).sum())} t {time.time()-t0:.0f}s',
                  flush=True)
    print('histogram', sorted(hist.items(), key=lambda x: x[0])[:20], flush=True)
    print(f'DONE k={k} best {best[0]*256:.6f}/256 good '
          f'{int((best[2]<1e-9).sum())}/35 words {best[1]} '
          f't {time.time()-t0:.0f}s', flush=True)


if __name__ == '__main__':
    main()
