# -*- coding: utf-8 -*-
"""Local rigidity of the 34/35 near-solution on the 34-cut variety.

The near-solution psi0 satisfies 34 of the 35 four-party cuts exactly.  The
tangent space of the variety {psi : the 34 cuts are max mixed} at psi0 is the
kernel of the Jacobian J of the 34-cut constraints.  The Hessian of the 34-cut
loss L34 = sum_{S in C34} ||rho_S - I/256||^2 at psi0 equals J^dag J, so the
nullity of H34 equals the variety's local dimension (in the full real space,
including norm and global phase).

Known gauge zero modes: 8 single-party SU(4) directions (120), the global
phase (1) and the radial/norm direction (1): 122.

We estimate the Hessian on a random subspace orthogonal to the gauge and
report the Rayleigh quotients.  Extra near-zero eigenvalues would signal a
larger 34/35 family.
"""
import time
import numpy as np
import torch
from itertools import combinations

torch.set_default_dtype(torch.float64)
N = 65536
FAIL = (0, 2, 3, 5)


def cuts34():
    out = []
    for S in combinations(range(8), 4):
        if tuple(sorted(set(range(8)) - set(S))) not in out:
            if S != FAIL:
                out.append(S)
    return out


C34 = cuts34()


def loss34(p):
    psi = (p[:N] + 1j * p[N:])
    psi = psi / psi.norm()
    T = psi.reshape((4,) * 8)
    L = 0.0
    for S in C34:
        comp = [k for k in range(8) if k not in S]
        M = T.permute(*S, *comp).reshape(256, 256)
        rho = M @ M.conj().T
        L = L + (rho.conj() * rho).sum().real
    return L - 34 / 256


def grad(p):
    q = p.clone().requires_grad_(True)
    L = loss34(q)
    L.backward()
    return q.grad.detach().clone()


def psi0_real():
    import sys
    sys.path.insert(0, 'D:/lefttosolve/oma-research')
    from ame_fullopt import build_near
    psi = build_near().reshape(-1)
    psi = psi / np.linalg.norm(psi)
    return np.concatenate([psi.real, psi.imag])


def gauge_basis(p0):
    """Real tangent vectors of single-party U(4) + global phase + radial."""
    psi = p0[:N] + 1j * p0[N:]
    psi = psi / np.linalg.norm(psi)
    T = psi.reshape((4,) * 8)
    vecs = []
    # anti-Hermitian 4x4 generators: i*symmetric-real and antisymmetric-real
    gens = []
    for a in range(4):
        for b in range(a, 4):
            E = np.zeros((4, 4), complex)
            E[a, b] = 1j
            E[b, a] = 1j
            gens.append(E)
    for a in range(4):
        for b in range(a + 1, 4):
            E = np.zeros((4, 4), complex)
            E[a, b] = 1
            E[b, a] = -1
            gens.append(E)
    assert len(gens) == 16
    for party in range(8):
        for E in gens:
            dT = np.tensordot(E, T, axes=([1], [party]))
            dT = np.moveaxis(dT, 0, party)
            d = dT.reshape(-1)
            vecs.append(np.concatenate([d.real, d.imag]))
    # radial and global phase
    vecs.append(p0.copy())                       # radial
    vecs.append(np.concatenate([-psi.imag, psi.real]))  # global phase
    return np.array(vecs)


def main():
    p0 = psi0_real()
    t0 = time.time()
    g0 = grad(torch.tensor(p0))
    print('grad norm at psi0:', float(g0.norm()), 'time', time.time() - t0)
    G = gauge_basis(p0)
    # orthonormalize gauge basis (SVD)
    U, s, Vt = np.linalg.svd(G, full_matrices=False)
    rank = int((s > 1e-8).sum())
    Qg = Vt[:rank].conj().T   # (2N, rank): right singular vectors live in state space
    print('gauge rank', rank)
    rng = np.random.default_rng(0)
    k = 12
    k = 12
    Vs = []
    for i in range(k):
        v = rng.standard_normal(2 * N)
        v -= Qg @ (Qg.T @ v)
        v /= np.linalg.norm(v)
        Vs.append(v)
    V = np.array(Vs)
    # Hessian on the subspace via finite differences of the gradient
    eps = 1e-4
    H = np.zeros((k, k))
    t0 = time.time()
    for j in range(k):
        gp = grad(torch.tensor(p0 + eps * V[j]))
        gm = grad(torch.tensor(p0 - eps * V[j]))
        Hv = ((gp - gm) / (2 * eps)).numpy()
        Hv -= Qg @ (Qg.T @ Hv)   # keep in complement
        H[:, j] = V @ Hv
    print('HVP time', time.time() - t0)
    H = (H + H.T) / 2
    w = np.linalg.eigvalsh(H)
    print('subspace Rayleigh eigenvalues (ascending):')
    print(w)
    print('smallest / largest:', w[0], w[-1])


if __name__ == '__main__':
    main()
