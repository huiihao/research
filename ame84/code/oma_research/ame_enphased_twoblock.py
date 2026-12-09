# -*- coding: utf-8 -*-
"""Two blocks of enphased GF(4) AME(4,4) states coupled by four gates.

The GF(4) block psi[x,y,x+y,x+omega y] = 1/4 can be enphased on its 16 support
entries; any phases preserve 2-unitarity (each reshuffling keeps one unit-modulus
entry per row/column).  We optimize the 32 block phases together with the four
two-ququart gates (U = expm(i H)) on the 35-cut loss.

Usage: python -X utf8 ame_enphased_twoblock.py SEED ITERS LR
"""
import sys
import time
import numpy as np
import torch
from itertools import combinations

torch.set_default_dtype(torch.float64)
N = 8
I256 = torch.eye(256, dtype=torch.complex128) / 256
subs = []
for S in combinations(range(8), 4):
    if tuple(sorted(set(range(8)) - set(S))) not in subs:
        subs.append(S)

MUL = [[0, 0, 0, 0], [0, 1, 2, 3], [0, 2, 3, 1], [0, 3, 1, 2]]


def gf_block(phi):
    idx = []
    for x in range(4):
        for y in range(4):
            flat = ((x * 4 + y) * 4 + (x ^ y)) * 4 + (x ^ MUL[2][y])
            idx.append(flat)
    idx = torch.tensor(idx)
    vals = torch.exp(1j * phi.reshape(-1)) / 4.0
    psi = torch.zeros(256, dtype=torch.complex128).scatter(0, idx, vals)
    return psi.reshape(4, 4, 4, 4)


def build_state(phiA, phiB, Hs):
    A = gf_block(phiA)
    B = gf_block(phiB)
    T = torch.kron(A.reshape(-1), B.reshape(-1)).reshape((4,) * 8)
    T = T.permute(0, 4, 1, 5, 2, 6, 3, 7).reshape(16, 16, 16, 16)
    for ax in range(4):
        U = torch.linalg.matrix_exp(1j * Hs[ax])
        T = torch.moveaxis(T, ax, 0)
        T = torch.einsum('ij,j...->i...', U, T)
        T = torch.moveaxis(T, 0, ax)
    T = T.reshape((4,) * 8).permute(0, 2, 4, 6, 1, 3, 5, 7)
    return T / T.norm()


def loss_of(T):
    L = 0.0
    for S in subs:
        comp = [k for k in range(8) if k not in S]
        M = T.permute(*S, *comp).reshape(256, 256)
        rho = M @ M.conj().T
        L = L + ((rho - I256).conj() * (rho - I256)).sum().real
    return L


def devs_of(T):
    out = []
    for S in subs:
        comp = [k for k in range(8) if k not in S]
        M = T.permute(*S, *comp).reshape(256, 256)
        rho = M @ M.conj().T
        out.append(float(((rho - I256).conj() * (rho - I256)).sum().real))
    return np.array(out)


def main():
    seed = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    iters = int(sys.argv[2]) if len(sys.argv) > 2 else 1500
    lr = float(sys.argv[3]) if len(sys.argv) > 3 else 0.02
    torch.set_num_threads(2)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    phiA = torch.tensor(rng.uniform(0, 2 * np.pi, (4, 4))).requires_grad_(True)
    phiB = torch.tensor(rng.uniform(0, 2 * np.pi, (4, 4))).requires_grad_(True)
    Hs = []
    for _ in range(4):
        A = 0.3 * (torch.randn(16, 16, dtype=torch.complex128)
                   + 1j * torch.randn(16, 16, dtype=torch.complex128))
        Hs.append(((A + A.conj().T) / 2).clone().requires_grad_(True))
    opt = torch.optim.Adam([phiA, phiB] + Hs, lr=lr)
    best = 1e9
    best_T = None
    t0 = time.time()
    for it in range(iters):
        opt.zero_grad()
        T = build_state(phiA, phiB, Hs)
        L = loss_of(T)
        L.backward()
        opt.step()
        with torch.no_grad():
            for H in Hs:
                H.copy_((H + H.conj().T) / 2)
        v = float(L.detach())
        if v < best:
            best = v
            best_T = T.detach().clone()
        if it % 200 == 0 or it == iters - 1:
            d = devs_of(best_T)
            print(f'[enph s{seed}] it {it} L {v:.6f} ({v*256:.3f}/256) '
                  f'best {best:.6f} ({best*256:.3f}/256) good {int((d<1e-9).sum())} '
                  f't {time.time()-t0:.0f}s', flush=True)
    out = f'D:/lefttosolve/oma-research/enph_twoblock_s{seed}.npy'
    np.save(out, best_T.numpy())
    print(f'[enph s{seed}] DONE best {best:.9f} ({best*256:.5f}/256) saved {out}',
          flush=True)


if __name__ == '__main__':
    main()
