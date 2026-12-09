# -*- coding: utf-8 -*-
"""Damped Newton-CG (trust-region) optimization of the 35-cut AME(8,4) loss.

Parameters: real p (131072); psi = (p[:N] + i p[N:])/norm.  Gradient via autograd,
Hessian-vector products via central finite differences of the gradient.  Each outer
step solves (H + lambda I) delta = -g by CG, with backtracking line search.

Usage: python -X utf8 ame_newton.py INIT SEED EPS STEPS CGITERS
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


def grad(p):
    q = p.clone().requires_grad_(True)
    L = loss_of(q)
    L.backward()
    return q.grad.detach().clone()


def hvp(p, v, eps=1e-5):
    gp = grad(p + eps * v)
    gm = grad(p - eps * v)
    return (gp - gm) / (2 * eps)


def cg_solve(p, g, lam, iters):
    x = torch.zeros_like(g)
    r = -g.clone()
    d = r.clone()
    rr = float((r * r).sum())
    for i in range(iters):
        Hd = hvp(p, d) + lam * d
        dHd = float((d * Hd).sum())
        if dHd <= 1e-18:
            break
        alpha = rr / dHd
        x = x + alpha * d
        r = r - alpha * Hd
        rr_new = float((r * r).sum())
        if rr_new < 1e-16 * max(1.0, float((g * g).sum())):
            break
        d = r + (rr_new / rr) * d
        rr = rr_new
    return x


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


def load_init(kind, seed, eps):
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
    p0 = np.concatenate([psi.real, psi.imag])
    if eps > 0:
        rng = np.random.default_rng(seed)
        p0 = p0 + eps * (rng.standard_normal(p0.size) / np.sqrt(p0.size))
        p0 = p0 / np.linalg.norm(p0)
    return torch.tensor(p0)


def main():
    kind, seed, eps, steps, cg_iters = (sys.argv[1], int(sys.argv[2]),
                                        float(sys.argv[3]), int(sys.argv[4]),
                                        int(sys.argv[5]))
    torch.set_num_threads(2)
    p = load_init(kind, seed, eps)
    best = float(loss_of(p)); best_p = p.numpy().copy()
    lam = 1e-3
    t0 = time.time()
    for k in range(steps):
        g = grad(p)
        gn = float(g.norm())
        if gn < 1e-10:
            print(f'[{kind} s{seed}] grad converged at step {k}', flush=True)
            break
        delta = cg_solve(p, g, lam, cg_iters)
        # backtracking
        t = 1.0
        L0 = float(loss_of(p))
        gd = float((g * delta).sum())
        while t > 1e-6:
            Lnew = float(loss_of(p + t * delta))
            if Lnew <= L0 + 1e-4 * t * gd:
                break
            t *= 0.5
        p = p + t * delta
        Lnew = float(loss_of(p))
        if Lnew < best:
            best = Lnew
            best_p = p.numpy().copy()
        lam = max(1e-8, lam * (0.3 if Lnew <= L0 else 3.0))
        d = devs_of(torch.tensor(best_p))
        print(f'[{kind} s{seed} eps{eps}] step {k} L {Lnew:.9f} '
              f'({Lnew*256:.4f}/256) best {best:.9f} ({best*256:.4f}/256) '
              f'gn {gn:.2e} t {t:.2e} lam {lam:.1e} good {int((d<1e-9).sum())} '
              f'[{time.time()-t0:.0f}s]', flush=True)
    out = f'D:/lefttosolve/oma-research/newton_{kind}_s{seed}_e{int(eps*1000)}.npy'
    np.save(out, best_p)
    print(f'[{kind} s{seed}] DONE best {best:.12f} ({best*256:.6f}/256) saved {out}',
          flush=True)


if __name__ == '__main__':
    main()
