# -*- coding: utf-8 -*-
"""Phase-orbit optimization of 256x256 Hadamard bases for AME(8,4).

State: T = H/256 with H = diag(e^{i alpha}) H_base diag(e^{i beta}).
H stays exactly Hadamard for any phases (row/column phases preserve |entries| = 1
and unitarity).  We minimize the 35-cut loss over the 512 phases.

Usage: python -X utf8 ame_flatphase.py BASE SEED ITERS [WARM]
  BASE in {syl, h4syl, f4, f4syl, bush, bush2, singer}
  WARM optional path to an npz with alpha/beta from a previous run (same order).
"""
import sys
import time
import numpy as np
import torch
from itertools import combinations

sys.path.insert(0, 'D:/lefttosolve/agents/hadamard_families')
import core  # noqa: E402

torch.set_default_dtype(torch.float64)
N = 256
I256 = torch.eye(N, dtype=torch.complex128) / N
SUBS = [S for S in combinations(range(8), 4) if 0 in S]
assert len(SUBS) == 35


def sylvester(n):
    m = n.bit_length() - 1
    idx = np.arange(n)
    par = np.array([[bin(int(i & j)).count('1') & 1 for j in idx] for i in idx])
    return (1 - 2 * par).astype(np.complex128)


def fourier_ququart():
    F4 = np.array([[1, 1, 1, 1], [1, 1j, -1, -1j],
                   [1, -1, 1, -1], [1, -1j, -1, 1j]], dtype=np.complex128)
    H = np.array([[1.0 + 0j]])
    for _ in range(4):
        H = np.kron(H, F4)
    return H


def h4_sylvester64():
    H4 = np.kron(np.array([[1, 1], [1, -1]]), np.array([[1, 1], [1, -1]]))
    return np.kron(H4.astype(np.complex128), sylvester(64))


def f4_sylvester64():
    F4 = np.array([[1, 1, 1, 1], [1, 1j, -1, -1j],
                   [1, -1, 1, -1], [1, -1j, -1, 1j]], dtype=np.complex128)
    return np.kron(F4, sylvester(64))


def bush_base(variant=0):
    """Kharaghani Bush-type order 256 from a 16x16 Hadamard K."""
    K = core.sylvester_hadamard(16).astype(np.int64)
    m = 16
    rows = K  # row 0 is all ones for this ordering
    if variant == 1:
        perm = [0] + list(np.random.default_rng(7).permutation(np.arange(1, m)))
        rows = K[perm]
    H = np.zeros((m * m, m * m), dtype=np.float64)
    for i in range(m):
        for j in range(m):
            r = rows[(j - i) % m]
            H[i * m:(i + 1) * m, j * m:(j + 1) * m] = np.outer(r, r)
    return H.astype(np.complex128)


def singer_base():
    D = core.singer_difference_set_z255()
    H = core.hadamard_from_difference_set(D, 255)
    return H.astype(np.complex128)


def get_base(name):
    if name == 'syl':
        return sylvester(256)
    if name == 'h4syl':
        return h4_sylvester64()
    if name == 'f4':
        return fourier_ququart()
    if name == 'f4syl':
        return f4_sylvester64()
    if name == 'bush':
        return bush_base(0)
    if name == 'bush2':
        return bush_base(1)
    if name == 'singer':
        return singer_base()
    raise ValueError(name)


def state_from_phases(Hb, alpha, beta):
    ph = torch.exp(1j * alpha)[:, None] * torch.exp(1j * beta)[None, :]
    H = ph * Hb
    return H.reshape((4,) * 8) / 256.0


def loss_of_T(T):
    L = 0.0
    for S in SUBS:
        comp = [k for k in range(8) if k not in S]
        M = T.permute(*S, *comp).reshape(256, 256)
        rho = M @ M.conj().T
        L = L + ((rho - I256).conj() * (rho - I256)).sum().real
    return L


def devs_of_T(T):
    out = []
    for S in SUBS:
        comp = [k for k in range(8) if k not in S]
        M = T.permute(*S, *comp).reshape(256, 256)
        rho = M @ M.conj().T
        out.append(float(((rho - I256).conj() * (rho - I256)).sum().real))
    return np.array(out)


def main():
    name = sys.argv[1] if len(sys.argv) > 1 else 'syl'
    seed = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    iters = int(sys.argv[3]) if len(sys.argv) > 3 else 600
    warm = sys.argv[4] if len(sys.argv) > 4 else None
    lr = float(sys.argv[5]) if len(sys.argv) > 5 else 0.05
    torch.set_num_threads(2)
    Hbn = get_base(name)
    assert np.abs(Hbn).min() > 0.999 and np.abs(Hbn).max() < 1.001
    assert np.abs(Hbn @ Hbn.conj().T - 256 * np.eye(256)).max() < 1e-8
    Hb = torch.tensor(Hbn, dtype=torch.complex128)
    torch.manual_seed(seed)
    if warm:
        d = np.load(warm)
        alpha = torch.tensor(d['alpha'], dtype=torch.float64)
        beta = torch.tensor(d['beta'], dtype=torch.float64)
    else:
        alpha = torch.tensor(np.random.default_rng(seed).uniform(0, 2 * np.pi, 256))
        beta = torch.tensor(np.random.default_rng(seed + 10000).uniform(0, 2 * np.pi, 256))
    alpha = alpha.clone().requires_grad_(True)
    beta = beta.clone().requires_grad_(True)
    opt = torch.optim.Adam([alpha, beta], lr=lr)
    best = 1e9
    best_ab = None
    t0 = time.time()
    for it in range(iters):
        opt.zero_grad()
        T = state_from_phases(Hb, alpha, beta)
        L = loss_of_T(T)
        L.backward()
        opt.step()
        v = float(L.detach())
        if v < best:
            best = v
            best_ab = (alpha.detach().clone(), beta.detach().clone())
        if it % 50 == 0 or it == iters - 1:
            Tb = state_from_phases(Hb, *best_ab)
            db = devs_of_T(Tb)
            print(f'[{name} s{seed}] it {it} L {v:.6f} ({v*256:.2f}/256) '
                  f'best {best:.6f} ({best*256:.2f}/256) good {int((db<1e-9).sum())} '
                  f't {time.time()-t0:.0f}s', flush=True)
    a, b = best_ab
    H = (np.exp(1j * a.numpy())[:, None] * Hbn * np.exp(1j * b.numpy())[None, :])
    out = f'D:/lefttosolve/oma-research/flatphase_{name}_s{seed}.npz'
    np.savez(out, H=H, alpha=a.numpy(), beta=b.numpy())
    print(f'[{name} s{seed}] DONE best {best:.9f} ({best*256:.5f}/256) saved {out}', flush=True)


if __name__ == '__main__':
    main()
