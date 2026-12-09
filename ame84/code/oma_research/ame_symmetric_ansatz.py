# -*- coding: utf-8 -*-
"""Permutation-invariant (symmetric) ansatz for AME(8,4).

A state invariant under all party permutations has the same 4-party marginal on
every 4-subset, so the 35-cut AME condition reduces to the single condition
rho_{0,1,2,3} = I/256.  The symmetric subspace of (C^4)^{otimes 8} has dimension
C(11,3) = 165 (multisets of 8 symbols from 4).  We optimize over its coefficients.
"""
import sys
import time
import numpy as np
import torch
from itertools import combinations_with_replacement

torch.set_default_dtype(torch.float64)
N = 8
D = 4
DIM = D ** N
I256 = torch.eye(256, dtype=torch.complex128) / 256


def symmetric_basis():
    multisets = list(combinations_with_replacement(range(D), N))
    idx = {ms: i for i, ms in enumerate(multisets)}
    B = torch.zeros((len(multisets), DIM), dtype=torch.float64)
    for v in range(DIM):
        t = v
        digits = [0] * N
        for k in range(N - 1, -1, -1):
            digits[k] = t % D
            t //= D
        ms = tuple(sorted(digits))
        B[idx[ms], v] += 1.0
    return B


def loss_of(c, B):
    psi = c @ B
    psi = psi / psi.norm()
    M = psi.reshape(256, 256)
    rho = M @ M.conj().T
    return ((rho - I256).conj() * (rho - I256)).sum().real


def main():
    seed = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    iters = int(sys.argv[2]) if len(sys.argv) > 2 else 2000
    lr = float(sys.argv[3]) if len(sys.argv) > 3 else 0.05
    torch.set_num_threads(2)
    torch.manual_seed(seed)
    B = symmetric_basis().to(torch.complex128)
    n = B.shape[0]
    rng = np.random.default_rng(seed)
    c0 = torch.tensor(rng.standard_normal(n) + 1j * rng.standard_normal(n),
                      dtype=torch.complex128)
    c = c0.clone().requires_grad_(True)
    opt = torch.optim.Adam([c], lr=lr)
    best = 1e9
    best_c = None
    t0 = time.time()
    for it in range(iters):
        opt.zero_grad()
        L = loss_of(c, B)
        L.backward()
        opt.step()
        v = float(L.detach())
        if v < best:
            best = v
            best_c = c.detach().clone()
        if it % 200 == 0 or it == iters - 1:
            print(f'[sym s{seed}] it {it} L {v:.9f} ({v*256:.3f}/256) '
                  f'best {best:.9f} ({best*256:.3f}/256) t {time.time()-t0:.0f}s',
                  flush=True)
    print(f'[sym s{seed}] DONE best {best:.9f} ({best*256:.5f}/256)', flush=True)
    np.save(f'D:/lefttosolve/oma-research/sym_{seed}.npy', best_c.numpy())


if __name__ == '__main__':
    main()
