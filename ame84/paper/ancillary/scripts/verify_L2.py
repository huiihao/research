# -*- coding: utf-8 -*-
"""Verify the best L=2 screen-guided union states in complex128 on all 35 cuts.

Word masks are in G-qubit labeling (bit q = G-qubit q); word_psi needs the
reversed masks.  State: |G> + t e^{i phi} W|G>, phi fixed by the screen parity.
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


def rev16(x):
    return int('{:016b}'.format(x)[::-1], 2)


def build(a, b, par, t):
    phi = (1 - par) * np.pi / 2.0
    psi = np.array(U.word_psi(psiG, 0, 0), dtype=complex) + \
        t * np.exp(1j * phi) * np.array(U.word_psi(psiG, rev16(a), rev16(b)),
                                       dtype=complex)
    return psi / np.linalg.norm(psi)


def prof(psi):
    """35-cut deviations and ranks (numpy complex128 + torch svdvals)."""
    psi = psi / np.linalg.norm(psi)
    T = psi.reshape((4,) * 8)
    devs = []
    ranks = []
    for S in U.subs:
        c = [k for k in range(8) if k not in S]
        M = T.transpose(list(S) + c).reshape(256, 256)
        rho = M @ M.conj().T
        devs.append(float(np.linalg.norm(rho - np.eye(256) / 256) ** 2))
        sv = torch.linalg.svdvals(torch.tensor(M))
        ranks.append(int((sv > 1e-6).sum()))
    return np.array(devs), np.array(ranks)


def best_t(a, b, par, lo=0.05, hi=20.0, n=120):
    U0 = U.subs[0] if False else (0, 3, 5, 6)
    comp = [k for k in range(8) if k not in U0]
    w2 = torch.tensor(U.word_psi(psiG, rev16(a), rev16(b)))
    w1 = torch.tensor(U.word_psi(psiG, 0, 0))
    phi = (1 - par) * np.pi / 2.0
    best = (1e9, 0.0)
    for t in np.geomspace(lo, hi, n):
        psi = w1 + t * np.exp(1j * phi) * w2
        psi = psi / psi.norm()
        T = psi.reshape((2,) * 16).reshape((4,) * 8)
        M = T.permute(*U0, *comp).reshape(256, 256)
        rho = M @ M.conj().T
        dev = float(((rho - U.I256).conj() * (rho - U.I256)).sum().real)
        if dev < best[0]:
            best = (dev, t)
    return best


def main():
    t0 = time.time()
    words = [(0, 5, 0), (0, 6, 0), (0, 9, 0), (0, 10, 0), (1, 0, 0), (0, 1, 0)]
    if len(sys.argv) > 1:
        words = []
        for arg in sys.argv[1:]:
            aa, bb, pp = [int(x) for x in arg.split(',')]
            words.append((aa, bb, pp))
    for (a, b, par) in words:
        dev, t = best_t(a, b, par)
        psi = build(a, b, par, t)
        devs, ranks = prof(psi)
        i = int(np.argmax(devs))
        print('word a=%d b=%d par=%d: best t %.4f fail dev %.6f/256 rank %d '
              'good %d/35 total %.4f/256 [%s %.4f r%d] %.0fs' % (
                  a, b, par, t, dev * 256, ranks[i],
                  int((devs < 1e-9).sum()), devs.sum() * 256,
                  U.subs[i], devs[i] * 256, ranks[i], time.time() - t0),
              flush=True)
        if dev * 256 < 3.0:
            np.save('D:/lefttosolve/oma-research/union_L2_low_%d_%d.npy' % (a, b), psi)


if __name__ == '__main__':
    main()
