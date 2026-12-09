# -*- coding: utf-8 -*-
"""SLOCC filtering of the flat 32/35 state.

Each party applies an invertible 4x4 filter A_p = expm(G_p) (complex G_p), so the
state is (A_0 (x) ... (x) A_7) psi_flat / norm.  Non-unitary filters can change
the marginal ranks and spectra; the family has 8*32 real parameters.

Usage: python -X utf8 ame_sloc_filter.py SEED ITERS [LR]
"""
import sys
import time
import numpy as np
import torch
from itertools import combinations

torch.set_default_dtype(torch.float64)
SUBS = [S for S in combinations(range(8), 4) if 0 in S]
I256 = torch.eye(256, dtype=torch.complex128) / 256
T0 = None  # set in main from the STATE argument


def filtered(Gs):
    T = T0
    for p in range(8):
        A = torch.linalg.matrix_exp(Gs[p])
        T = torch.moveaxis(T, p, 0)
        T = torch.einsum('ij,j...->i...', A, T)
        T = torch.moveaxis(T, 0, p)
    return T / T.norm()


def loss_of(T):
    L = 0.0
    for S in SUBS:
        comp = [k for k in range(8) if k not in S]
        M = T.permute(*S, *comp).reshape(256, 256)
        rho = M @ M.conj().T
        L = L + ((rho - I256).conj() * (rho - I256)).sum().real
    return L


def devs_of(T):
    out = []
    for S in SUBS:
        comp = [k for k in range(8) if k not in S]
        M = T.permute(*S, *comp).reshape(256, 256)
        rho = M @ M.conj().T
        out.append(float(((rho - I256).conj() * (rho - I256)).sum().real))
    return np.array(out)


def main():
    global T0
    seed = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    iters = int(sys.argv[2]) if len(sys.argv) > 2 else 500
    lr = float(sys.argv[3]) if len(sys.argv) > 3 else 0.01
    state_path = (sys.argv[5] if len(sys.argv) > 5
                  else 'D:/lefttosolve/oma-research/syl32_state.npy')
    tag = state_path.replace('\\', '/').split('/')[-1].split('.')[0]
    T0 = torch.tensor(np.load(state_path), dtype=torch.complex128)
    torch.set_num_threads(2)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    scale = float(sys.argv[4]) if len(sys.argv) > 4 else (0.0 if seed == 0 else 0.05)
    Gs = []
    for p in range(8):
        G = torch.tensor(scale * (rng.standard_normal((4, 4))
                                  + 1j * rng.standard_normal((4, 4))),
                         dtype=torch.complex128)
        Gs.append(G.clone().requires_grad_(True))
    # gradient at the starting point
    T = filtered(Gs)
    L = loss_of(T)
    L.backward()
    gn = float(torch.sqrt(sum((g.grad.abs() ** 2).sum() for g in Gs)))
    print(f'[slocc s{seed}] start loss {float(L):.9f} ({float(L)*256:.3f}/256) '
          f'grad norm {gn:.4e}', flush=True)
    opt = torch.optim.Adam(Gs, lr=lr)
    best = float(L)
    best_T = T.detach().clone()
    t0 = time.time()
    for it in range(iters):
        opt.zero_grad()
        T = filtered(Gs)
        L = loss_of(T)
        L.backward()
        opt.step()
        v = float(L.detach())
        if v < best:
            best = v
            best_T = T.detach().clone()
        if it % 50 == 0 or it == iters - 1:
            d = devs_of(best_T)
            print(f'[slocc s{seed}] it {it} L {v:.6f} ({v*256:.3f}/256) '
                  f'best {best:.6f} ({best*256:.3f}/256) good {int((d<1e-9).sum())} '
                  f't {time.time()-t0:.0f}s', flush=True)
    out = f'D:/lefttosolve/oma-research/slocc_{tag}_{seed}.npz'
    np.savez(out, T=best_T.numpy(), devs=devs_of(best_T))
    print(f'[slocc s{seed}] DONE best {best:.9f} ({best*256:.5f}/256) saved {out}',
          flush=True)


if __name__ == '__main__':
    main()
