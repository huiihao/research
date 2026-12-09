# -*- coding: utf-8 -*-
"""L=4 union-stabilizer phase-consistency screen and magnitude scan.

Extends the L=3 analysis: for words (I,W2,W3,W4) all six pair Hermiticity
parities sigma_ij must be cut independent, and every triangle must satisfy
sigma_ij + sigma_ik + sigma_jk = 1 (mod 2).  Then alpha_l = r_l i^{1-sigma_1l}
satisfies all 34 flat-cut conditions for arbitrary real magnitudes; scan
(r2,r3,r4) for the failing-cut marginal (rank <= 16 L^2 = 256).
"""
import numpy as np
import torch
import time

torch.set_default_dtype(torch.float64)
try:
    torch.set_num_threads(2)
except Exception:
    pass
import union_screen as SS
import union_stab as U
import union_L3 as L3

psiG = SS.psiG
t0 = time.time()

words = L3.word_list()
passers = [w for w in words
           if w not in SS.Sset and L3.pair_sigma((0, 0), w) is not None]
print('L=2 passers:', len(passers), flush=True)

rng = np.random.default_rng(555)
quads = []
trials = 0
while len(quads) < 150 and trials < 60000:
    trials += 1
    i, j, k = rng.choice(len(passers), size=3, replace=False)
    ws = [passers[i], passers[j], passers[k]]
    # distinct branches
    ok = True
    for x in range(3):
        for y in range(x + 1, 3):
            if (ws[x][0] ^ ws[y][0], ws[x][1] ^ ws[y][1]) in SS.Sset:
                ok = False
    if not ok:
        continue
    sig = {}
    for x in range(3):
        for y in range(x + 1, 3):
            s = L3.pair_sigma(ws[x], ws[y])
            if s is None:
                ok = False
                break
            sig[(x, y)] = s
        if not ok:
            break
    if not ok:
        continue
    s12 = L3.pair_sigma((0, 0), ws[0])
    s13 = L3.pair_sigma((0, 0), ws[1])
    s14 = L3.pair_sigma((0, 0), ws[2])
    s23, s24, s34 = sig[(0, 1)], sig[(0, 2)], sig[(1, 2)]
    if (s12 ^ s13 ^ s23) != 1 or (s12 ^ s14 ^ s24) != 1:
        continue
    if (s13 ^ s14 ^ s34) != 1 or (s23 ^ s24 ^ s34) != 1:
        continue
    quads.append((ws, (s12, s13, s14)))
print('consistent quadruples: %d (trials %d, %.0fs)' % (
    len(quads), trials, time.time() - t0), flush=True)
if not quads:
    raise SystemExit

grid = [-4.0, -2.0, -1.0, -0.5, 0.5, 1.0, 2.0, 4.0]
grid2 = [0.5, 1.0, 2.0]
best = (1e9, None, None)
nscan = 0
stash = {}
for (ws, sigs) in quads:
    allw = [(0, 0)] + ws
    Ms = [L3.branch_mat(w) for w in allw]
    ph = [1.0, 1j ** (1 - sigs[0]), 1j ** (1 - sigs[1]), 1j ** (1 - sigs[2])]
    lb = 1e9
    arg = None
    for r2 in grid2:
        for r3 in grid:
            for r4 in grid:
                al = [1.0, r2 * ph[1], r3 * ph[2], r4 * ph[3]]
                d = L3.fail_dev(Ms, al)
                if d < lb:
                    lb = d
                    arg = (r2, r3, r4)
    nscan += 1
    if lb < best[0]:
        best = (lb, (ws, sigs), arg)
        stash = {'Ms': Ms, 'arg': arg, 'ph': ph, 'ws': allw}
        print('NEW BEST dev %.4f/256 rank %d ws %s sigs %s r %s t %.0f' % (
            lb * 256, L3.rank_of(Ms, [1.0, arg[0] * ph[1], arg[1] * ph[2],
                                       arg[2] * ph[3]]),
            ws, sigs, arg, time.time() - t0), flush=True)
    if nscan % 30 == 0:
        print(' scanned %d quads best %.4f/256 t %.0f' % (
            nscan, best[0] * 256, time.time() - t0), flush=True)
    if time.time() - t0 > 260:
        print('budget reached at %d quads' % nscan, flush=True)
        break

print('DONE scanned %d best dev %.6f/256 r %s' % (
    nscan, best[0] * 256, best[2]), flush=True)
if best[1] is not None:
    ws, sigs = best[1]
    r2, r3, r4 = best[2]
    al = [1.0, r2 * 1j ** (1 - sigs[0]), r3 * 1j ** (1 - sigs[1]),
          r4 * 1j ** (1 - sigs[2])]
    psi = sum(al[l] * torch.tensor(
        U.word_psi(psiG, SS.rev16(w[0]), SS.rev16(w[1])))
        for l, w in enumerate([(0, 0)] + ws))
    dd = U.devs_from_psi(psi).detach().numpy()
    print('VERIFY best: good %d/35 loss %.4f/256 max %.4f/256' % (
        int((dd < 1e-9).sum()), float(dd.sum()) * 256, float(dd.max()) * 256),
        flush=True)
    np.save('D:/lefttosolve/oma-research/union_L4_scr_state.npy',
            (psi / psi.norm()).detach().numpy())
    np.savez('D:/lefttosolve/oma-research/union_L4_scr_config.npz',
             ws=np.array(ws), alpha=np.array(al), devs=dd, sigs=np.array(sigs))
