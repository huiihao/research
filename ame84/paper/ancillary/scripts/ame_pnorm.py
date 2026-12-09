# -*- coding: utf-8 -*-
"""Power / min-max losses for the 35-cut AME(8,4) search.

The standard loss L2 = sum_A d_A concentrates the defect on one cut
(plateau 3/256).  Losses Lp = sum_A d_A^p with p>1, and the smooth
max (log-sum-exp), prefer spreading the defect over all cuts and may
reach regions with full-rank marginals and lower total deviation.

Usage:
  python -X utf8 ame_pnorm.py INIT SEED EPS LOSS ITERS [BETA]
    INIT in {near, gf4, sparse, rand}
    LOSS in {l2, l4, l8, lmax}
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


def state_of(p):
    psi = p[:N] + 1j * p[N:]
    return psi / psi.norm()


def devs_of(psi, keep=False):
    T = psi.reshape((4,) * 8)
    out = []
    for S in subs:
        comp = [k for k in range(8) if k not in S]
        M = T.permute(*S, *comp).reshape(256, 256)
        rho = M @ M.conj().T
        out.append(((rho - I256).conj() * (rho - I256)).sum().real)
    return torch.stack(out)


def loss_of(p, loss, beta):
    psi = state_of(p)
    d = devs_of(psi)
    if loss == 'l2':
        return d.sum()
    if loss == 'l4':
        return (d * d).sum()
    if loss == 'l8':
        return (d ** 4).sum()
    if loss == 'lmax':
        return torch.logsumexp(beta * d, dim=0) / beta
    raise ValueError(loss)


def metrics(p):
    psi = state_of(p)
    d = devs_of(psi).detach().numpy()
    return float(d.sum()), float(d.max()), int((d < 1e-12).sum()), d


def load_init(kind, seed, eps):
    if kind.startswith('pfile:'):
        p0 = np.load(kind[6:]).astype(float)
        p0 = p0 / np.linalg.norm(p0)
        if eps > 0:
            rng = np.random.default_rng(seed)
            p0 = p0 + eps * (rng.standard_normal(p0.size) / np.sqrt(p0.size))
            p0 = p0 / np.linalg.norm(p0)
        return torch.tensor(p0)
    if kind == 'gf4':
        T = np.load('D:/lefttosolve/oma-research/site_gf4_graph34.npy')
    elif kind == 'sparse':
        T = np.load('D:/lefttosolve/oma-research/sparse1024.npy').reshape((4,) * 8)
    elif kind == 'near':
        import ame_fullopt as A
        T = A.build_near()
    elif kind == 'rand':
        rng0 = np.random.default_rng(seed)
        v = rng0.standard_normal(2 * N) / np.sqrt(2 * N)
        T = (v[:N] + 1j * v[N:]).reshape((4,) * 8)
    else:
        raise ValueError(kind)
    psi = np.asarray(T, dtype=complex).reshape(-1)
    psi = psi / np.linalg.norm(psi)
    p0 = np.concatenate([psi.real, psi.imag])
    if eps > 0:
        rng = np.random.default_rng(seed)
        p0 = p0 + eps * (rng.standard_normal(p0.size) / np.sqrt(p0.size))
        p0 = p0 / np.linalg.norm(p0)
    return torch.tensor(p0)


def main():
    kind = sys.argv[1]
    seed = int(sys.argv[2])
    eps = float(sys.argv[3])
    loss = sys.argv[4]
    iters = int(sys.argv[5])
    beta = float(sys.argv[6]) if len(sys.argv) > 6 else 200.0
    torch.set_num_threads(2)
    p = load_init(kind, seed, eps)
    p.requires_grad_(True)
    # scale loss to O(1): choose factor so gradient magnitudes are healthy
    scale = {'l2': 1.0, 'l4': 1e4, 'l8': 1e10, 'lmax': 1.0}[loss]
    opt = torch.optim.LBFGS([p], lr=1.0, max_iter=20, history_size=50,
                            tolerance_grad=1e-16, tolerance_change=1e-18,
                            line_search_fn='strong_wolfe')
    best = {'l2': 1e9, 'p': p.detach().numpy().copy(),
            'md': 1e9, 'pm': p.detach().numpy().copy()}
    t0 = time.time()

    def closure():
        opt.zero_grad()
        L = scale * loss_of(p, loss, beta)
        L.backward()
        L2, maxd, ngood, _ = metrics(p)
        if L2 < best['l2']:
            best['l2'] = L2
            best['p'] = p.detach().numpy().copy()
        if maxd < best['md']:
            best['md'] = maxd
            best['pm'] = p.detach().numpy().copy()
        return L

    calls = max(1, iters // 20)
    for k in range(calls):
        L = opt.step(closure)
        if k % 2 == 0 or k == calls - 1:
            L2, maxd, ngood, d = metrics(p)
            top = np.sort(d)[::-1][:4]
            print(f'[{kind} s{seed} e{eps} {loss} b{beta:g}] call {k} '
                  f'L {float(L):.6e} L2 {L2:.9f} ({L2*256:.4f}/256) '
                  f'maxd {maxd:.6e} ({maxd*256:.3f}/256) good {ngood} '
                  f'top {np.array2string(top, precision=3)} '
                  f'[{time.time()-t0:.0f}s]', flush=True)
    tag = kind.replace('/', '_').replace(':', '_').replace('.', '')
    out = f'D:/lefttosolve/oma-research/pnorm_{loss}_{tag}_s{seed}_e{int(eps*1000)}_b{int(beta)}.npy'
    outm = f'D:/lefttosolve/oma-research/pnormm_{loss}_{tag}_s{seed}_e{int(eps*1000)}_b{int(beta)}.npy'
    np.save(out, best['p'])
    np.save(outm, best['pm'])
    print(f'[{kind} s{seed} {loss}] DONE bestL2 {best["l2"]:.9f} '
          f'({best["l2"]*256:.6f}/256) bestmax {best["md"]:.6e} saved {out} | {outm}',
          flush=True)


if __name__ == '__main__':
    main()
