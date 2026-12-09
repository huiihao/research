# -*- coding: utf-8 -*-
"""Broad random sampling of union-stabilizer states.

For random 16-qubit graph states G, random or few-qubit Pauli word sets with
L=2,3,4, optimize the complex coefficients on the 35-cut loss.  Records base
(L=1) loss, number of flat cuts of the base, and the best union loss.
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


def opt(psiG, words, starts, iters=12):
    phis = [torch.tensor(U.word_psi(psiG, a, b)) for (a, b) in words]
    L = len(phis)
    best = None
    for alpha0 in starts:
        p = torch.tensor(np.concatenate([alpha0.real, alpha0.imag]),
                         requires_grad=True)
        optm = torch.optim.LBFGS([p], lr=0.5, max_iter=iters, history_size=20,
                                 tolerance_grad=1e-14, tolerance_change=1e-16,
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
    return best


def words_rand(rng, L):
    ws = [(0, 0)]
    for _ in range(L - 1):
        ws.append((int(rng.integers(1, 1 << 16)), int(rng.integers(1, 1 << 16))))
    return ws


def words_fewq(rng, L):
    k = int(rng.integers(1, 6))  # support on k qubits
    ws = [(0, 0)]
    for _ in range(L - 1):
        ws.append((int(rng.integers(1, 1 << k)), int(rng.integers(1, 1 << k))))
    return ws


def words_party(rng, L):
    ps = rng.choice(8, size=2, replace=False)  # words on at most two parties
    qs = []
    for p in ps:
        qs += [2 * int(p), 2 * int(p) + 1]
    m = 0
    for q in qs:
        m |= 1 << q
    ws = [(0, 0)]
    for _ in range(L - 1):
        ws.append((int(rng.integers(1, m + 1)) & m, int(rng.integers(1, m + 1)) & m))
    return ws


def main():
    budget = float(sys.argv[1]) if len(sys.argv) > 1 else 200.0
    mode = sys.argv[2] if len(sys.argv) > 2 else 'all'
    t0 = time.time()
    rng = np.random.default_rng(777)
    best = {'loss': 1e9}
    ncfg = 0
    while time.time() - t0 < budget:
        G = U.random_graph(rng)
        psiG = U.graph_psi(G)
        dbase = U.devs_from_psi(torch.tensor(psiG))
        lbase = float(dbase.sum())
        nflat = int((dbase.numpy() < 1e-9).sum())
        for L in (2, 3, 4):
            if mode == 'rand':
                w = words_rand(rng, L)
            elif mode == 'fewq':
                w = words_fewq(rng, L)
            elif mode == 'party':
                w = words_party(rng, L)
            else:
                w = [words_rand, words_fewq, words_party][int(rng.integers(3))](rng, L)
            if len(set(w)) < L:
                continue
            a1 = np.ones(L) / np.sqrt(L)
            a2 = np.exp(2j * np.pi * rng.random(L)) / np.sqrt(L)
            a3 = np.zeros(L, dtype=complex)
            a3[0] = 1.0
            b = opt(psiG, w, [a1, a2, a3])
            ncfg += 1
            if b['best'] < best['loss']:
                best = {'loss': b['best'], 'd': b['d'], 'G': G, 'w': w,
                        'L': L, 'lbase': lbase, 'nflat': nflat}
                print('NEW BEST L=%d loss %.4f/256 (base %.4f, flat %d/35) good %d t %.0f' % (
                    L, b['best'] * 256, lbase * 256, nflat,
                    int((b['d'] < 1e-9).sum()), time.time() - t0), flush=True)
        if ncfg % 30 < 3:
            print(' cfg %d L=%d best %.4f/256 base %.4f flat %d t %.0f' % (
                ncfg, 0, best['loss'] * 256, lbase * 256, nflat,
                time.time() - t0), flush=True)
    print('DONE mode %s ncfg %d best %.6f/256 L=%d base %.4f flat %d' % (
        mode, ncfg, best['loss'] * 256, best.get('L', -1),
        best.get('lbase', -1) * 256, best.get('nflat', -1)), flush=True)
    if 'G' in best:
        np.savez('D:/lefttosolve/oma-research/union_broad_best_%s.npz' % mode,
                 G=best['G'], words=np.array(best['w']), devs=best['d'])


if __name__ == '__main__':
    main()
