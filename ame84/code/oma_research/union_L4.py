# -*- coding: utf-8 -*-
"""L=4 union-stabilizer tests on the exact GF(4) graph-state base.

Base: site_gf4_graph_G.npy (16-qubit F2 graph state == site GF(4) state),
34/35 flat cuts, failing cut (0,3,5,6) with rank 16.

Theory being tested:
  * every Pauli word factorizes across cuts, so all branches W_l|G> have the
    SAME marginal spectrum; on the base's 34 flat cuts each branch is I/256,
    and the cross term for a pair is (1/256) * a single Pauli.  Hence L=2
    cannot be flat on any cut where the base is flat.
  * on the failing cut every branch has rank 16, so the union marginal has
    rank <= L^2 * 16; L=2 -> 64, L=3 -> 144 (both < 256); only L=4 can reach 256.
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
d0 = U.devs_from_psi(torch.tensor(psiG))
print('base loss %.4f/256 good %d/35 max %.2f/256' % (
    float(d0.sum()) * 256, int((d0.numpy() < 1e-9).sum()),
    float(d0.max()) * 256), flush=True)


def ranks_of(psi):
    psi = psi / psi.norm()
    T = psi.reshape((2,) * 16).reshape((4,) * 8)
    ranks = []
    for S in U.subs:
        c = [k for k in range(8) if k not in S]
        M = T.permute(*S, *c).reshape(256, 256)
        sv = torch.linalg.svdvals(M)
        ranks.append(int((sv > 1e-6).sum()))
    return np.array(ranks)


def test(words, starts, iters=18, tag=''):
    phis = [torch.tensor(U.word_psi(psiG, a, b)) for (a, b) in words]
    L = len(phis)
    best = None
    t0 = time.time()
    for si, alpha0 in enumerate(starts):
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
        print('  [%s start %d] loss %.4f/256 good %d [%.0fs]' % (
            tag, si, state['best'] * 256,
            int((state['d'] < 1e-9).sum()), time.time() - t0), flush=True)
        if best is None or state['best'] < best['best']:
            best = state
    al = best['p'][:L] + 1j * best['p'][L:]
    psi = sum(torch.tensor(al[l]) * phis[l] for l in range(L))
    psi = (psi / psi.norm()).detach()
    dd = U.devs_from_psi(psi)
    rr = ranks_of(psi)
    bad = np.argsort(-dd.numpy())[:3]
    print('[%s] BEST %.6f/256 good %d/35' % (
        tag, float(dd.sum()) * 256, int((dd.numpy() < 1e-9).sum())), flush=True)
    for j in bad:
        if dd[j] > 1e-9:
            print('   cut %s dev %.3f/256 rank %d' % (
                U.subs[j], float(dd[j]) * 256, rr[j]), flush=True)
    np.savez('D:/lefttosolve/oma-research/union_L4_%s.npz' % tag,
             G=G, words=np.array(words, dtype=np.int64),
             alpha=best['p'], devs=dd.numpy(), ranks=rr)
    return float(dd.sum())


if __name__ == '__main__':
    which = 'all' if len(sys.argv) < 2 else sys.argv[1]
    rng = np.random.default_rng(12345)
    results = {}
    # party-0-local X group (qubits 0,1)
    w1 = [(0, 0), (1, 0), (2, 0), (3, 0)]
    # across failing cut: qubit 0 in U0, qubit 2 not in U0
    w2 = [(0, 0), (1 | 4, 0), (0, 1 | 4), (1 | 4, 1 | 4)]
    # X group on two qubits of two different parties, both in U0 (qubits 0,6)
    w3 = [(0, 0), (1, 0), (1 << 6, 0), (1 | (1 << 6), 0)]
    # random 4 (include identity)
    ra = rng.integers(1, 1 << 16, size=3)
    rb = rng.integers(1, 1 << 16, size=3)
    w4 = [(0, 0)] + [(int(ra[i]), int(rb[i])) for i in range(3)]
    sets = {'party0_X': w1, 'across_XZ': w2, 'U0pair_X': w3, 'random': w4}
    a_ones = np.ones(4) / 2.0
    a_sig = np.array([1, 1, -1, 1]) / 2.0
    a_rand = np.exp(2j * np.pi * rng.random(4)) / 2.0
    starts = [a_ones, a_sig, a_rand, np.exp(2j * np.pi * rng.random(4)) / 2.0]
    for nm, w in sets.items():
        if which != 'all' and which != nm:
            continue
        results[nm] = test(w, starts, tag=nm)
    print('SUMMARY', {k: round(v * 256, 4) for k, v in results.items()},
          flush=True)
