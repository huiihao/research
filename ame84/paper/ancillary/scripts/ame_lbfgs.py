# -*- coding: utf-8 -*-
"""Full-amplitude L-BFGS optimization of the 35-cut AME(8,4) loss.

Parameters: real vector p of length 131072; psi = (p[:N] + i p[N:]) / norm.
Gradient: analytic via autograd.  Optimizer: torch LBFGS with strong Wolfe line
search (history 50), outer loop of max_iter=20 calls.

Usage: python -X utf8 ame_lbfgs.py INIT SEED EPS ITERS
  INIT in {gf4, near}; EPS noise scale.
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


def loss_of(p):
    psi = p[:N] + 1j * p[N:]
    psi = psi / psi.norm()
    T = psi.reshape((4,) * 8)
    L = 0.0
    for S in subs:
        comp = [k for k in range(8) if k not in S]
        M = T.permute(*S, *comp).reshape(256, 256)
        rho = M @ M.conj().T
        L = L + ((rho - I256).conj() * (rho - I256)).sum().real
    return L


def devs_of(p):
    psi = p[:N] + 1j * p[N:]
    psi = psi / psi.norm()
    T = psi.reshape((4,) * 8)
    out = []
    for S in subs:
        comp = [k for k in range(8) if k not in S]
        M = T.permute(*S, *comp).reshape(256, 256)
        rho = M @ M.conj().T
        out.append(float(((rho - I256).conj() * (rho - I256)).sum().real))
    return np.array(out)


def load_init(kind):
    if kind == 'gf4':
        T = np.load('D:/lefttosolve/oma-research/site_gf4_graph34.npy')
    elif kind == 'sparse':
        T = np.load('D:/lefttosolve/oma-research/sparse1024.npy').reshape((4,) * 8)
    elif kind == 'near':
        import ame_fullopt as A
        T = A.build_near()
    else:
        raise ValueError(kind)
    psi = np.asarray(T, dtype=complex).reshape(-1)
    psi = psi / np.linalg.norm(psi)
    return np.concatenate([psi.real, psi.imag])


def main():
    kind = sys.argv[1] if len(sys.argv) > 1 else 'gf4'
    seed = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    eps = float(sys.argv[3]) if len(sys.argv) > 3 else 0.05
    iters = int(sys.argv[4]) if len(sys.argv) > 4 else 300
    torch.set_num_threads(2)
    rng = np.random.default_rng(seed)
    p0 = load_init(kind)
    if eps > 0:
        p0 = p0 + eps * (rng.standard_normal(p0.size) / np.sqrt(p0.size))
        p0 = p0 / np.linalg.norm(p0)
    p = torch.tensor(p0)
    p.requires_grad_(True)
    opt = torch.optim.LBFGS([p], lr=1.0, max_iter=20, history_size=50,
                            tolerance_grad=1e-13, tolerance_change=1e-15,
                            line_search_fn='strong_wolfe')
    state = {'best': 1e9, 'best_p': p0.copy(), 't0': time.time()}

    def closure():
        opt.zero_grad()
        L = loss_of(p)
        L.backward()
        v = float(L.detach())
        if v < state['best']:
            state['best'] = v
            state['best_p'] = p.detach().numpy().copy()
        return L

    calls = max(1, iters // 20)
    for k in range(calls):
        L = opt.step(closure)
        if k % 5 == 0 or k == calls - 1:
            d = devs_of(torch.tensor(state['best_p']))
            print(f'[{kind} s{seed} eps{eps}] call {k} L {float(L):.9f} '
                  f'({float(L)*256:.4f}/256) best {state["best"]:.9f} '
                  f'({state["best"]*256:.4f}/256) good {int((d<1e-9).sum())} '
                  f't {time.time()-state["t0"]:.0f}s', flush=True)
    out = f'D:/lefttosolve/oma-research/lbfgs_{kind}_s{seed}_e{int(eps*1000)}.npy'
    np.save(out, state['best_p'])
    print(f'[{kind} s{seed} eps{eps}] DONE best {state["best"]:.12f} '
          f'({state["best"]*256:.6f}/256) saved {out}', flush=True)


if __name__ == '__main__':
    main()
