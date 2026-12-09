# -*- coding: utf-8 -*-
"""Structured L=2,3,4 union-stabilizer tests on the exact GF(4) graph-state base.

Rank theorem: every Pauli word factorizes across every cut and preserves the
marginal spectrum, so every branch W_l|G> has marginal rank 16 on the failing
cut (0,3,5,6).  Each of the L^2 blocks Tr_B(phi_l phi_l'^dag) has rank <= 16,
hence rank rho_fail <= 16 L^2:
    L=2 -> 64  (best possible dev 1/64-1/256 = 3/256)
    L=3 -> 144 (dev >= 1/256 possible only with rank ~128)
    L=4 -> 256 (dev 0 possible in principle)
We optimize alpha on the 35-cut loss and record good cuts and failing rank.
"""
import numpy as np
import torch
import sys
import time

torch.set_default_dtype(torch.float64)
try:
    torch.set_num_threads(2)
except Exception:
    pass
import union_stab as U

G = np.load('D:/lefttosolve/oma-research/site_gf4_graph_G.npy')
psiG = U.graph_psi(G)


def ranks_of(psi):
    psi = psi / psi.norm()
    T = psi.reshape((2,) * 16).reshape((4,) * 8)
    out = []
    for S in U.subs:
        c = [k for k in range(8) if k not in S]
        M = T.permute(*S, *c).reshape(256, 256)
        sv = torch.linalg.svdvals(M)
        out.append(int((sv > 1e-6).sum()))
    return np.array(out)


def opt(words, starts, iters=15):
    phis = [torch.tensor(U.word_psi(psiG, a, b)) for (a, b) in words]
    L = len(phis)
    best = None
    for alpha0 in starts:
        p = torch.tensor(np.concatenate([alpha0.real, alpha0.imag]),
                         requires_grad=True)
        optm = torch.optim.LBFGS([p], lr=0.5, max_iter=iters, history_size=20,
                                 tolerance_grad=1e-15, tolerance_change=1e-17,
                                 line_search_fn='strong_wolfe')
        state = {'best': 1e9, 'p': p.detach().numpy().copy(), 'd': None}

        def closure():
            optm.zero_grad()
            al = p[:L] + 1j * p[L:]
            psi = sum(al[l] * phis[l] for l in range(L))
            d = U.devs_from_psi(psi)
            loss = d.sum()
            loss.backward()
            with torch.no_grad():
                v = float(d.sum())
                if v < state['best']:
                    state['best'] = v
                    state['p'] = p.detach().numpy().copy()
                    state['d'] = d.numpy().copy()
            return loss

        optm.step(closure)
        if best is None or state['best'] < best['best']:
            best = state
    al = best['p'][:L] + 1j * best['p'][L:]
    psi = sum(torch.tensor(al[l]) * phis[l] for l in range(L))
    psi = (psi / psi.norm()).detach()
    dd = U.devs_from_psi(psi)
    rr = ranks_of(psi)
    return best, dd, rr


def main():
    t0 = time.time()
    rng = np.random.default_rng(2024)
    sets = [
        ('party0X', [(0, 0), (1, 0), (2, 0), (3, 0)]),
        ('acrossX', [(0, 0), (1, 0), (4, 0), (5, 0)]),      # qubits 0 (U0), 2 (not)
        ('acrossXZ', [(0, 0), (5, 0), (0, 5), (5, 5)]),
        ('U0pairX', [(0, 0), (1, 0), (64, 0), (65, 0)]),    # qubits 0,6 both in U0
        ('compXZ', [(0, 0), (20, 0), (0, 20), (20, 20)]),   # qubits 2,4 both outside
        ('party0XZ', [(0, 0), (1, 0), (0, 1), (1, 1)]),     # X,Z,XZ on qubit 0
        ('globalXZ', [(0, 0), (65535, 0), (0, 65535)]),
        ('rand1', [(0, 0)] + [(int(rng.integers(1, 1 << 16)),
                               int(rng.integers(1, 1 << 16))) for _ in range(3)]),
        ('rand2', [(0, 0)] + [(int(rng.integers(1, 1 << 16)),
                               int(rng.integers(1, 1 << 16))) for _ in range(3)]),
        ('rand3', [(0, 0)] + [(int(rng.integers(1, 1 << 16)),
                               int(rng.integers(1, 1 << 16))) for _ in range(3)]),
    ]
    for nm, words in sets:
        for L in (2, 3, 4):
            w = words[:L]
            a1 = np.ones(L) / np.sqrt(L)
            a2 = np.exp(2j * np.pi * rng.random(L)) / np.sqrt(L)
            a3 = np.zeros(L, dtype=complex)
            a3[0] = 1.0
            try:
                best, dd, rr = opt(w, [a1, a2, a3])
                bad = np.argsort(-dd.numpy())[:2]
                extra = ''
                for j in bad:
                    if dd[j] > 1e-9:
                        extra += ' [%s %.3f r%d]' % (U.subs[j], float(dd[j]) * 256, rr[j])
                print('%s L=%d loss %.4f/256 good %d/35 alpha %s%s t %.0fs' % (
                    nm, L, float(dd.sum()) * 256, int((dd.numpy() < 1e-9).sum()),
                    np.round(best['p'][:L] + 1j * best['p'][L:], 3), extra,
                    time.time() - t0), flush=True)
                if float(dd.sum()) < 3.0 / 256 - 1e-9:
                    np.savez('D:/lefttosolve/oma-research/union_gf4_%.4g.npz' % (
                        float(dd.sum()) * 256), G=G, words=np.array(w),
                        alpha=best['p'], devs=dd.numpy(), ranks=rr)
            except Exception as e:
                print('%s L=%d ERROR %s' % (nm, L, e), flush=True)


if __name__ == '__main__':
    main()
