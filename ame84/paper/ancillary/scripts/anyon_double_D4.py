# -*- coding: utf-8 -*-
"""8-leg invariant (quantum-double disk/vacuum-flux) tensors for D=4 abelian
groups G=Z4 and G=Z2xZ2.

The state on 8 boundary ququarts is the equal superposition over flat boundary
configurations:  psi(g1..g8) = 1/sqrt(|G|^7) if sum_i g_i = 0 else 0.
Each leg carries the group algebra C[G] (dimension 4).  This is the natural
"quantum double" invariant tensor on a disk with 8 boundary edges.

We test all 35 four-party cuts and report ranks/deviations in units 1/256.
"""
import numpy as np
import torch
from itertools import combinations

torch.set_default_dtype(torch.float64)
try:
    torch.set_num_threads(2)
except Exception:
    pass

N = 1 << 16
subs = []
for S in combinations(range(8), 4):
    if tuple(sorted(set(range(8)) - set(S))) not in subs:
        subs.append(S)
I256 = torch.eye(256, dtype=torch.complex128) / 256


def digits(x):
    return [(x >> (2 * (7 - i))) & 3 for i in range(8)]


def build(kind):
    psi = np.zeros(N, dtype=np.complex128)
    cnt = 0
    for x in range(N):
        d = digits(x)
        if kind == 'z4':
            ok = (sum(d) % 4) == 0
        else:  # z2xz2: bitwise xor of the two-bit labels
            s = 0
            for v in d:
                s ^= v
            ok = s == 0
        if ok:
            psi[x] = 1.0
            cnt += 1
    assert cnt == 4 ** 7
    return psi / np.linalg.norm(psi)


def prof(psi, label):
    T = torch.tensor(psi).reshape((4,) * 8)
    devs = []
    ranks = []
    for S in subs:
        c = [k for k in range(8) if k not in S]
        M = T.permute(*S, *c).reshape(256, 256)
        rho = M @ M.conj().T
        devs.append(float(((rho - I256).conj() * (rho - I256)).sum().real))
        sv = torch.linalg.svdvals(M)
        ranks.append(int((sv > 1e-6).sum()))
    devs = np.array(devs)
    ranks = np.array(ranks)
    print('%s: total loss %.6f/256 = %.6f, good %d/35, max dev %.4f/256'
          % (label, devs.sum() * 256, devs.sum(), int((devs < 1e-9).sum()),
             devs.max() * 256))
    print('   per-cut dev set (units 1/256):', sorted(set(np.round(devs * 256, 6))))
    print('   rank set:', sorted(set(ranks.tolist())))
    i = int(np.argmax(devs))
    print('   worst cut', subs[i], 'dev %.6f/256 rank %d'
          % (devs[i] * 256, ranks[i]))
    # support size and amplitudes for the record
    nz = int((np.abs(psi) > 1e-12).sum())
    print('   support %d, amplitude %.6f' % (nz, float(np.abs(psi[psi != 0][0]))))


for kind, label in [('z4', 'D(Z4) vacuum-flux 8-leg'),
                    ('z2x2', 'D(Z2xZ2) vacuum-flux 8-leg')]:
    prof(build(kind), label)
