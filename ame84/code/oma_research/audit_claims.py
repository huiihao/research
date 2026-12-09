# -*- coding: utf-8 -*-
"""End-to-end audit of the numerical claims used in the manuscript."""
import numpy as np
import torch
from itertools import combinations
import ame_fullopt as AF
import ame_rank128 as R

subs = []
for S in combinations(range(8), 4):
    if tuple(sorted(set(range(8)) - set(S))) not in subs:
        subs.append(S)
I = np.eye(256) / 256


def prof(psi, label):
    psi = np.asarray(psi, dtype=complex).reshape(-1)
    psi = psi / np.linalg.norm(psi)
    T = psi.reshape((4,) * 8)
    ds = []
    ranks = []
    for S in subs:
        c = [k for k in range(8) if k not in S]
        M = T.transpose(list(S) + c).reshape(256, 256)
        rho = M @ M.conj().T
        ds.append(float(np.linalg.norm(rho - I) ** 2))
        ranks.append(int(np.linalg.matrix_rank(rho, 1e-9)))
    ds = np.array(ds)
    i = int(ds.argmax())
    print(f'{label}: L*256={ds.sum()*256:.6f} good={int((ds<1e-12).sum())}/35 '
          f'bad={subs[i]} rank={ranks[i]} max*256={ds.max()*256:.4f}')


print('=== near ===')
prof(AF.build_near(), 'near')
print('=== gf4 ===')
prof(np.load('site_gf4_graph34.npy'), 'gf4')
print('=== sparse ===')
prof(np.load('sparse1024.npy'), 'sparse')

R.set_U((0, 2, 3, 5))
p = np.load('rank128_near_s0.npy', allow_pickle=True)
params = [torch.tensor(np.asarray(x, dtype=float)) for x in p]
T = R.state_from(params)
prof(T.detach().numpy(), 'rank128-five')

T0 = np.load('sparse1024.npy')
psi0 = np.asarray(T0, dtype=complex).reshape(-1)
sup = np.nonzero(np.abs(psi0) > 1e-12)[0]
q = np.load('support_site_rand_s0.npy')
M = len(sup)
z = q[:M] + 1j * q[M:]
z = z / np.linalg.norm(z)
psi = np.zeros(65536, dtype=complex)
psi[sup] = z
prof(psi, 'support-1024-rand')
