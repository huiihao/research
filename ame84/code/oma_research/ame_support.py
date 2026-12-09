# -*- coding: utf-8 -*-
"""Fixed-support amplitude optimization for AME(8,4).

The site scanned FLAT phases on F2-linear supports; here the 1024 complex
AMPLITUDES on a fixed support are optimized (magnitudes free).  Bernal's
minimal-support exclusion only rules out support 4^4=256, so support 1024
(and 2048, ...) is legitimate for a solution; the 4-cut marginal rank can
be 256 even with 1024 nonzero amplitudes.

Supports are F2-linear: the row space of a 10x16 binary generator matrix G,
with every 4-party (8-bit) projection of rank 8 (so every 4-cut projection
is surjective onto 4^4 outcomes).

Usage:
  python -X utf8 ame_support.py site INIT SEED ITERS
  python -X utf8 ame_support.py gen  GSEED INIT SEED ITERS
    INIT in {flat, rand, gauss, near}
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


def digs(x):
    return [(int(x) >> (2 * (7 - i))) & 3 for i in range(8)]


def cut_arrays(support):
    """For each cut, the flat index g=row*256+col of every support vector."""
    ds = [digs(x) for x in support]
    out = []
    for S in subs:
        comp = [k for k in range(8) if k not in S]
        rows = np.array([sum(d[S[k]] * 4 ** (3 - k) for k in range(4)) for d in ds])
        cols = np.array([sum(d[comp[k]] * 4 ** (3 - k) for k in range(4)) for d in ds])
        out.append(torch.tensor(rows * 256 + cols, dtype=torch.long))
    return out


def loss_of(p, carr):
    M = p[:len(p) // 2] + 1j * p[len(p) // 2:]
    M = M / M.norm()
    L = 0.0
    for g in carr:
        flat = torch.zeros(N, dtype=torch.complex128).scatter_add(0, g, M)
        rho = flat.reshape(256, 256)
        rho = rho @ rho.conj().T
        L = L + ((rho - I256).conj() * (rho - I256)).sum().real
    return L


def devs_of(p, carr):
    M = p[:len(p) // 2] + 1j * p[len(p) // 2:]
    M = M / M.norm()
    out = []
    for g in carr:
        flat = torch.zeros(N, dtype=torch.complex128).scatter_add(0, g, M)
        rho = flat.reshape(256, 256)
        rho = rho @ rho.conj().T
        out.append(float(((rho - I256).conj() * (rho - I256)).sum().real))
    return np.array(out)


def support_site():
    T = np.load('D:/lefttosolve/oma-research/sparse1024.npy')
    psi = np.asarray(T, dtype=complex).reshape(-1)
    idx = np.nonzero(np.abs(psi) > 1e-12)[0]
    return idx, psi[idx]


def support_gen(gseed, dim=10):
    rng = np.random.default_rng(gseed)
    bits = 16
    size = 2 ** dim
    for _ in range(400):
        G = rng.integers(0, 2, size=(dim, bits))
        if np.linalg.matrix_rank(G, tol=1e-9) < dim:
            continue
        ok = True
        for S in subs:
            cols = []
            for i in S:
                cols += [2 * i, 2 * i + 1]
            if np.linalg.matrix_rank(G[:, cols], tol=1e-9) < 8:
                ok = False
                break
        if not ok:
            continue
        U = np.array([[(u >> k) & 1 for k in range(dim)] for u in range(size)])
        vecs = (U @ G) % 2
        sup = []
        for v in vecs:
            x = 0
            for i in range(8):
                d = int(v[2 * i] + 2 * v[2 * i + 1])
                x += d * (4 ** (7 - i))
            sup.append(x)
        sup = np.unique(np.array(sup))
        if len(sup) == size:
            return sup, None
    raise RuntimeError('no support found')


def main():
    mode = sys.argv[1]
    if mode == 'site':
        init = sys.argv[2]
        seed = int(sys.argv[3])
        iters = int(sys.argv[4])
        sup, psi0 = support_site()
    else:
        gseed = int(sys.argv[2])
        dim = int(sys.argv[3])
        init = sys.argv[4]
        seed = int(sys.argv[5])
        iters = int(sys.argv[6])
        sup, _ = support_gen(gseed, dim)
    torch.set_num_threads(2)
    carr = cut_arrays(sup)
    rng = np.random.default_rng(seed)
    M = len(sup)
    if init == 'flat' and mode == 'site':
        z = psi0 / np.linalg.norm(psi0)
    elif init == 'near':
        import ame_fullopt as A
        psi = np.asarray(A.build_near(), dtype=complex).reshape(-1)
        z = psi[sup]
        z = z / np.linalg.norm(z)
    elif init == 'gauss':
        z = rng.standard_normal(M) + 1j * rng.standard_normal(M)
        z = z / np.linalg.norm(z)
    else:  # random phases, flat magnitude
        ph = rng.uniform(0, 2 * np.pi, M)
        z = np.exp(1j * ph) / np.sqrt(M)
    p0 = np.concatenate([z.real, z.imag])
    p = torch.tensor(p0)
    p.requires_grad_(True)
    opt = torch.optim.LBFGS([p], lr=1.0, max_iter=20, history_size=50,
                            tolerance_grad=1e-16, tolerance_change=1e-18,
                            line_search_fn='strong_wolfe')
    t0 = time.time()
    best = {'L': 1e9, 'p': p0.copy()}

    def closure():
        opt.zero_grad()
        L = loss_of(p, carr)
        L.backward()
        v = float(L.detach())
        if v < best['L']:
            best['L'] = v
            best['p'] = p.detach().numpy().copy()
        return L

    calls = max(1, iters // 20)
    for k in range(calls):
        L = opt.step(closure)
        if k % 2 == 0 or k == calls - 1:
            d = devs_of(p.detach(), carr)
            print(f'[{mode} init{init} s{seed} g{gseed if mode=="gen" else "-"}] '
                  f'call {k} L {float(L):.9f} ({float(L)*256:.4f}/256) '
                  f'good {int((d<1e-12).sum())} max {d.max()*256:.3f}/256 '
                  f'[{time.time()-t0:.0f}s]', flush=True)
    tag = f'{mode}_{init}_s{seed}' + (f'_g{gseed}' if mode == 'gen' else '')
    np.save(f'D:/lefttosolve/oma-research/support_{tag}.npy', best['p'])
    print(f'[{tag}] DONE best {best["L"]:.9f} ({best["L"]*256:.4f}/256)', flush=True)


if __name__ == '__main__':
    main()
