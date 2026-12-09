# -*- coding: utf-8 -*-
"""Weighted-loss search on the 34-cut variety.

Fix a four-party cut U and minimize  d_U + lam * sum_{A != U} d_A.
With lam large the optimizer is driven onto the variety where the other 34
cuts are exactly I/256; the residual value of d_U then probes that variety.
Goal: find a component with d_U < 3/256 (or a solution, d_U = 0).

Usage:
  python -X utf8 ame_focus.py INIT SEED EPS LAM ITERS [U]
    U is four comma-separated parties (default 0,2,3,5).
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


def cut_index(U):
    s = set(U)
    c = set(range(8)) - s
    for i, S in enumerate(subs):
        if set(S) == s or set(S) == c:
            return i
    raise ValueError(U)


def state_of(p):
    psi = p[:N] + 1j * p[N:]
    return psi / psi.norm()


def devs_of(psi):
    T = psi.reshape((4,) * 8)
    out = []
    for S in subs:
        comp = [k for k in range(8) if k not in S]
        M = T.permute(*S, *comp).reshape(256, 256)
        rho = M @ M.conj().T
        out.append(((rho - I256).conj() * (rho - I256)).sum().real)
    return torch.stack(out)


def load_init(kind, seed, eps):
    if kind.startswith('pfile:'):
        p0 = np.load(kind[6:]).astype(float)
    elif kind == 'gf4':
        T = np.load('D:/lefttosolve/oma-research/site_gf4_graph34.npy')
        p0 = None
    elif kind == 'sparse':
        T = np.load('D:/lefttosolve/oma-research/sparse1024.npy').reshape((4,) * 8)
        p0 = None
    elif kind == 'near':
        import ame_fullopt as A
        T = A.build_near()
        p0 = None
    elif kind == 'rand':
        rng0 = np.random.default_rng(seed)
        v = rng0.standard_normal(2 * N) / np.sqrt(2 * N)
        p0 = v
        T = None
    else:
        raise ValueError(kind)
    if p0 is None:
        psi = np.asarray(T, dtype=complex).reshape(-1)
        psi = psi / np.linalg.norm(psi)
        p0 = np.concatenate([psi.real, psi.imag])
    p0 = p0 / np.linalg.norm(p0)
    if eps > 0:
        rng = np.random.default_rng(seed)
        p0 = p0 + eps * (rng.standard_normal(p0.size) / np.sqrt(p0.size))
        p0 = p0 / np.linalg.norm(p0)
    return torch.tensor(p0)


def main():
    kind = sys.argv[1]
    seed = int(sys.argv[2])
    eps = float(sys.argv[3])
    lam = float(sys.argv[4])
    iters = int(sys.argv[5])
    U = tuple(int(x) for x in (sys.argv[6].split(',') if len(sys.argv) > 6
                               else ['0', '2', '3', '5']))
    fi = cut_index(U)
    torch.set_num_threads(2)
    p = load_init(kind, seed, eps)
    p.requires_grad_(True)
    opt = torch.optim.LBFGS([p], lr=1.0, max_iter=20, history_size=50,
                            tolerance_grad=1e-16, tolerance_change=1e-18,
                            line_search_fn='strong_wolfe')
    tag = kind.replace('/', '_').replace(':', '_').replace('.', '')
    best = {'val': 1e9, 'good': -1, 'p': p.detach().numpy().copy()}
    best_any = {'l2': 1e9, 'p': p.detach().numpy().copy()}
    t0 = time.time()

    def loss_of(p):
        d = devs_of(state_of(p))
        return d[fi] + lam * (d.sum() - d[fi])

    def closure():
        opt.zero_grad()
        L = loss_of(p)
        L.backward()
        psi = state_of(p)
        d = devs_of(psi).detach().numpy()
        l2 = float(d.sum())
        ngood_others = int((np.delete(d, fi) < 1e-12).sum())
        # best feasible point: most exact among the other 34, then smallest d_U
        if ngood_others > best['good'] or (ngood_others == best['good'] and
                                           d[fi] < best['val']):
            best['good'] = ngood_others
            best['val'] = float(d[fi])
            best['p'] = p.detach().numpy().copy()
        if l2 < best_any['l2']:
            best_any['l2'] = l2
            best_any['p'] = p.detach().numpy().copy()
        return L

    calls = max(1, iters // 20)
    for k in range(calls):
        L = opt.step(closure)
        if k % 2 == 0 or k == calls - 1:
            psi = state_of(p)
            d = devs_of(psi).detach().numpy()
            others = np.delete(d, fi)
            print(f'[{tag} s{seed} e{eps} lam{lam:g} U{U}] call {k} '
                  f'L {float(L):.4e} dU {d[fi]:.6e} ({d[fi]*256:.4f}/256) '
                  f'others exact {int((others<1e-12).sum())}/34 '
                  f'sum others {others.sum():.4e} L2 {d.sum():.6f} '
                  f'[{time.time()-t0:.0f}s]', flush=True)
    out = f'D:/lefttosolve/oma-research/focus_{tag}_s{seed}_e{int(eps*1000)}_l{lam:g}.npy'
    np.save(out, best['p'])
    outa = f'D:/lefttosolve/oma-research/focusany_{tag}_s{seed}_e{int(eps*1000)}_l{lam:g}.npy'
    np.save(outa, best_any['p'])
    print(f'[tag] DONE best feasible {best["good"]}/34 exact, dU {best["val"]:.6e} '
          f'({best["val"]*256:.6f}/256); best L2 {best_any["l2"]:.6f} '
          f'({best_any["l2"]*256:.3f}/256) saved {out}', flush=True)


if __name__ == '__main__':
    main()
