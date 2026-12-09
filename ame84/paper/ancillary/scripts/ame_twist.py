# -*- coding: utf-8 -*-
"""Twisted cyclic-symmetry ansatz for AME(8,4).

States invariant under T = D(theta) C, where C is the cyclic shift of the
eight parties and D is a diagonal phase gate
    (D psi)(x) = exp(i sum_i theta_{i,x_i}) psi(x).
Consistency requires sum_i theta_{i,y} = 0 (mod 2 pi) for every digit y;
then T^8 = 1 and each C-orbit contributes one free complex amplitude.

We optimize the orbit amplitudes (8230 complex for the shift on Z_4^8) on
the 35-cut loss, for random twists and for the trivial twist theta = 0.

Usage: python -X utf8 ame_twist.py SEED ITERS [theta0]
"""
import sys
import time
import numpy as np
import torch
from itertools import combinations

torch.set_default_dtype(torch.float64)
N = 65536
subs = []
for S in combinations(range(8), 4):
    if tuple(sorted(set(range(8)) - set(S))) not in subs:
        subs.append(S)
I256 = torch.eye(256, dtype=torch.complex128) / 256
P4 = [4 ** (7 - i) for i in range(8)]


def shift(x):
    return (x % 16384) * 4 + (x // 16384)


def theta_of(x, th):
    return sum(th[i, (x // P4[i]) % 4] for i in range(8))


def build_orbits(th):
    rep = np.full(N, -1, dtype=np.int64)
    phase = np.zeros(N, dtype=np.complex128)
    reps = []
    for x in range(N):
        if rep[x] >= 0:
            continue
        k = len(reps)
        y = x
        cur_phase = 0.0
        # walk the orbit, assigning rep and phase
        for step in range(8):
            if rep[y] >= 0:
                break
            if step > 0:
                cur_phase += theta_of(y, th)
            rep[y] = k
            phase[y] = np.exp(1j * cur_phase)
            y = shift(y)
            if y == x:
                break
        reps.append(x)
    return rep, phase, len(reps)


def main():
    seed = int(sys.argv[1])
    iters = int(sys.argv[2])
    theta0 = len(sys.argv) > 3 and sys.argv[3] == 'theta0'
    torch.set_num_threads(2)
    rng = np.random.default_rng(seed)
    th = np.zeros((8, 4))
    if not theta0:
        # linear twist theta_{i,y} = phi_i * y with sum_i phi_i = 0:
        # consistent on every C-orbit (including short ones)
        phi = rng.uniform(0, 2 * np.pi, size=8)
        phi = phi - phi.mean()
        th = np.outer(phi, np.arange(4))
    rep, phase, K = build_orbits(th)
    print(f'twist seed {seed} theta0={theta0}: {K} orbits', flush=True)
    rep_t = torch.tensor(rep, dtype=torch.long)
    phase_t = torch.tensor(phase, dtype=torch.complex128)

    def state_of(p):
        a = p[:K] + 1j * p[K:]
        psi = a[rep_t] * phase_t
        return psi / psi.norm()

    def loss_of(p):
        psi = state_of(p)
        T = psi.reshape((4,) * 8)
        L = 0.0
        for S in subs:
            c = [k for k in range(8) if k not in S]
            M = T.permute(*S, *c).reshape(256, 256)
            rho = M @ M.conj().T
            L = L + ((rho - I256).conj() * (rho - I256)).sum().real
        return L

    def devs_of(p):
        psi = state_of(p)
        T = psi.reshape((4,) * 8)
        out = []
        for S in subs:
            c = [k for k in range(8) if k not in S]
            M = T.permute(*S, *c).reshape(256, 256)
            rho = M @ M.conj().T
            out.append(float(((rho - I256).conj() * (rho - I256)).sum().real))
        return np.array(out)

    p0 = rng.standard_normal(2 * K) / np.sqrt(2 * K)
    p0 = p0 / np.linalg.norm(p0)
    p = torch.tensor(p0)
    p.requires_grad_(True)
    opt = torch.optim.LBFGS([p], lr=1.0, max_iter=20, history_size=50,
                            tolerance_grad=1e-16, tolerance_change=1e-18,
                            line_search_fn='strong_wolfe')
    t0 = time.time()
    best = {'L': 1e9, 'p': p0.copy()}

    def closure():
        opt.zero_grad()
        L = loss_of(p)
        L.backward()
        v = float(L.detach())
        if v < best['L']:
            best['L'] = v
            best['p'] = p.detach().numpy().copy()
        return L

    calls = max(1, iters // 20)
    for k in range(calls):
        L = opt.step(closure)
        if k % 1 == 0:
            d = devs_of(p.detach())
            print(f'[twist s{seed} t0={theta0}] call {k} L {float(L):.6f} '
                  f'({float(L)*256:.4f}/256) good {int((d<1e-9).sum())} '
                  f'max {d.max()*256:.4f}/256 [{time.time()-t0:.0f}s]',
                  flush=True)
    tag = f'{seed}_' + ('theta0' if theta0 else 'rand')
    np.save(f'D:/lefttosolve/oma-research/twist_{tag}.npy', best['p'])
    np.save(f'D:/lefttosolve/oma-research/twist_theta_{tag}.npy', th)
    print(f'[twist {tag}] DONE best {best["L"]:.6f} ({best["L"]*256:.4f}/256)',
          flush=True)


if __name__ == '__main__':
    main()
