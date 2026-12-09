# -*- coding: utf-8 -*-
"""Two-block construction with MIXED AME(4,4) blocks.

Block A: the GF(4) MOLS state; block B: the O16 (real, non-stabilizer) AME(4,4)
state.  Four two-ququart unitaries act on the pairs (i, 4+i).  We optimize the
35-cut loss over the four gates (unitary via U = expm(i H), H Hermitian).

Usage: python -X utf8 ame_mixedblock.py seed iters lr
"""
import sys
import time

import numpy as np
import torch
from itertools import combinations

torch.set_default_dtype(torch.float64)


def subs35():
    out = []
    for S in combinations(range(8), 4):
        if tuple(sorted(set(range(8)) - set(S))) not in out:
            out.append(S)
    return out


SUBS = subs35()
I256 = torch.eye(256, dtype=torch.complex128) / 256


def gf_block():
    mul = [[0, 0, 0, 0], [0, 1, 2, 3], [0, 2, 3, 1], [0, 3, 1, 2]]
    psi = np.zeros((4,) * 4, dtype=complex)
    for x in range(4):
        for y in range(4):
            psi[x, y, x ^ y, x ^ mul[2][y]] = 0.25
    return psi


def o16_block():
    o = np.load('D:/lefttosolve/agents/tensor_code/O16_state.npy')
    return o.reshape(4, 4, 4, 4).astype(complex)


def build_state(Hs, mode='mixed'):
    if mode == 'o16o16':
        psiA = o16_block()
    else:
        psiA = gf_block()
    psiB = o16_block() if mode in ('mixed', 'o16o16') else gf_block()
    psi8 = np.kron(psiA.reshape(-1), psiB.reshape(-1)).reshape((4,) * 8)
    T = torch.tensor(psi8, dtype=torch.complex128)
    # bring the pair axes to the front: (0,4,1,5,2,6,3,7)
    T = T.permute(0, 4, 1, 5, 2, 6, 3, 7).reshape(16, 16, 16, 16)
    for ax in range(4):
        U = torch.linalg.matrix_exp(1j * Hs[ax])
        T = torch.moveaxis(T, ax, 0)
        T = torch.einsum('ij,j...->i...', U, T)
        T = torch.moveaxis(T, 0, ax)
    T = T.reshape((4,) * 8).permute(0, 2, 4, 6, 1, 3, 5, 7)
    return T


def loss(T):
    L = 0.0
    for S in SUBS:
        comp = [k for k in range(8) if k not in S]
        M = T.permute(*S, *comp).reshape(256, 256)
        rho = M @ M.conj().T
        L = L + (rho.conj() * rho).sum().real
    return L - 35 / 256


def main():
    seed = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    iters = int(sys.argv[2]) if len(sys.argv) > 2 else 4000
    lr = float(sys.argv[3]) if len(sys.argv) > 3 else 0.02
    mode = sys.argv[4] if len(sys.argv) > 4 else 'mixed'
    torch.manual_seed(seed)
    # Hermitian parameters: random small
    Hs = []
    for _ in range(4):
        A = 0.1 * (torch.randn(16, 16, dtype=torch.complex128)
                   + 1j * torch.randn(16, 16, dtype=torch.complex128))
        Hs.append(((A + A.conj().T) / 2).clone().requires_grad_(True))
    opt = torch.optim.Adam(Hs, lr=lr)
    best = 1e9
    best_T = None
    t0 = time.time()
    for it in range(iters):
        opt.zero_grad()
        T = build_state(Hs, mode)
        L = loss(T)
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
            print(f'[{mode} s{seed}] it {it} L {v:.9f} ({v*256:.4f}/256) '
                  f'best {best:.9f} t {time.time()-t0:.1f}s', flush=True)
    print(f'[{mode} s{seed}] DONE best {best:.9f} ({best*256:.5f}/256)', flush=True)
    if best_T is not None:
        Tn = best_T.numpy()
        np.save(f'D:/lefttosolve/oma-research/mixedblock_{mode}_s{seed}.npy', Tn)
        I = np.eye(256) / 256
        devs = []
        for S in SUBS:
            comp = [k for k in range(8) if k not in S]
            M = np.transpose(Tn, list(S) + comp).reshape(256, 256)
            rho = M @ M.conj().T
            devs.append(float(np.linalg.norm(rho - I) ** 2))
        devs = np.array(devs)
        order = np.argsort(devs)[::-1]
        print('top deviations:', [(SUBS[i], round(devs[i] * 256, 6)) for i in order[:5]], flush=True)
        print('good cuts:', int((devs < 1e-9).sum()), '/35', flush=True)


if __name__ == '__main__':
    main()
