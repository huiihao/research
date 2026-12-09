# -*- coding: utf-8 -*-
"""Rank-128 constrained search for a 34/35 state with a single uniform defect.

Fix U = (0,2,3,5).  Parameterize the flattening across U as
    M_U = A B^dag / sqrt(128),   A, B complex 256x128 with orthonormal columns.
Then rho_U = M_U M_U^dag = A A^dag / 128 is uniform of rank 128, so
d_U = 1/128 - 1/256 = 1/256.  Minimize the deviations of the other 34 cuts.
If they reach zero, the state has loss exactly 1/256 < 3/256.

Usage:
  python -X utf8 ame_rank128.py INIT SEED ITERS
    INIT in {rand, near}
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


def set_U(U0):
    global U, comp, order, perm, fi
    U = tuple(U0)
    comp = [k for k in range(8) if k not in U]
    order = list(U) + comp
    perm = [order.index(i) for i in range(8)]
    fi = None
    for i, S in enumerate(subs):
        if set(S) == set(U) or set(S) == set(range(8)) - set(U):
            fi = i
    assert fi is not None


set_U((0, 2, 3, 5))


def orthonormalize(X):
    """X complex (256,128) -> isometry with the same column space."""
    G = X.conj().T @ X
    lam, V = torch.linalg.eigh(G)
    lam = lam.clamp_min(1e-14)
    invsqrt = V @ torch.diag(lam.pow(-0.5).to(V.dtype)) @ V.conj().T
    return X @ invsqrt


def state_from(params):
    Ar, Ai, Br, Bi = params
    A = orthonormalize(Ar + 1j * Ai)
    B = orthonormalize(Br + 1j * Bi)
    M = (A @ B.conj().T) / np.sqrt(128.0)
    Tp = M.reshape((4,) * 8)
    return Tp.permute(*perm)


def devs_of(T):
    out = []
    for S in subs:
        c = [k for k in range(8) if k not in S]
        M = T.permute(*S, *c).reshape(256, 256)
        rho = M @ M.conj().T
        out.append(((rho - I256).conj() * (rho - I256)).sum().real)
    return torch.stack(out)


def init_params(kind, seed, rng):
    if kind == 'rand':
        Ar = rng.standard_normal((256, 128)) / np.sqrt(256 * 128)
        Ai = rng.standard_normal((256, 128)) / np.sqrt(256 * 128)
        Br = rng.standard_normal((256, 128)) / np.sqrt(256 * 128)
        Bi = rng.standard_normal((256, 128)) / np.sqrt(256 * 128)
    elif kind in ('near', 'gf4', 'sparse'):
        if kind == 'near':
            import ame_fullopt as A0
            T = np.asarray(A0.build_near(), dtype=complex).reshape((4,) * 8)
        elif kind == 'gf4':
            T = np.load('D:/lefttosolve/oma-research/site_gf4_graph34.npy').reshape((4,) * 8)
        else:
            T = np.load('D:/lefttosolve/oma-research/sparse1024.npy').reshape((4,) * 8)
        psi0 = np.asarray(T, dtype=complex).reshape(-1)
        psi0 = psi0 / np.linalg.norm(psi0)
        T = psi0.reshape((4,) * 8)
        M = np.transpose(T, axes=list(U) + comp).reshape(256, 256)
        u, s, vh = np.linalg.svd(M)
        Ar = np.zeros((256, 128)); Ai = np.zeros((256, 128))
        Br = np.zeros((256, 128)); Bi = np.zeros((256, 128))
        Ar[:, :64] = u[:, :64].real; Ai[:, :64] = u[:, :64].imag
        Br[:, :64] = vh.conj().T[:, :64].real; Bi[:, :64] = vh.conj().T[:, :64].imag
        Ar[:, 64:] = rng.standard_normal((256, 64)) / np.sqrt(256 * 64)
        Ai[:, 64:] = rng.standard_normal((256, 64)) / np.sqrt(256 * 64)
        Br[:, 64:] = rng.standard_normal((256, 64)) / np.sqrt(256 * 64)
        Bi[:, 64:] = rng.standard_normal((256, 64)) / np.sqrt(256 * 64)
    else:
        raise ValueError(kind)
    return [torch.tensor(x) for x in (Ar, Ai, Br, Bi)]


def main():
    kind = sys.argv[1]
    seed = int(sys.argv[2])
    iters = int(sys.argv[3]) if len(sys.argv) > 3 else 60
    if len(sys.argv) > 4:
        set_U(tuple(int(x) for x in sys.argv[4].split(',')))
    torch.set_num_threads(2)
    rng = np.random.default_rng(seed)
    params = init_params(kind, seed, rng)
    for p in params:
        p.requires_grad_(True)
    opt = torch.optim.LBFGS(params, lr=1.0, max_iter=20, history_size=50,
                            tolerance_grad=1e-16, tolerance_change=1e-18,
                            line_search_fn='strong_wolfe')
    t0 = time.time()
    best = {'s': 1e9, 'p': [x.detach().numpy().copy() for x in params]}
    other_idx = [i for i in range(len(subs)) if i != fi]

    def closure():
        opt.zero_grad()
        T = state_from(params)
        d = devs_of(T)
        L = d[other_idx].sum()
        L.backward()
        with torch.no_grad():
            s = float(d[other_idx].sum())
            if s < best['s']:
                best['s'] = s
                best['p'] = [x.detach().numpy().copy() for x in params]
        return L

    calls = max(1, iters // 20)
    for k in range(calls):
        L = opt.step(closure)
        if k % 1 == 0:
            with torch.no_grad():
                T = state_from(params)
                d = devs_of(T).numpy()
                print(f'[{kind} s{seed} rank128] call {k} others '
                      f'{float(np.delete(d, fi).sum()):.6e} '
                      f'({float(np.delete(d, fi).sum())*256:.4f}/256) '
                      f'dU {d[fi]:.6e} ({d[fi]*256:.4f}/256) '
                      f'total {d.sum():.6f} ({d.sum()*256:.4f}/256) '
                      f'[{time.time()-t0:.0f}s]', flush=True)
    utag = ''.join(str(x) for x in U)
    out = f'D:/lefttosolve/oma-research/rank128_{kind}_s{seed}_u{utag}.npy'
    np.save(out, np.array(best['p']))
    print(f'[{kind} s{seed}] DONE best others {best["s"]:.8e} '
          f'({best["s"]*256:.6f}/256) saved {out}', flush=True)


if __name__ == '__main__':
    main()
