"""Differentiable 35-cut loss in PyTorch (complex128), for row/col phase families.

Convention identical to ame_core.devs_H:
  T = H/256, M_S = T.transpose(S+comp).reshape(256,256),
  dev_S = || M_S M_S^dag - I/256 ||_F^2,  loss = sum_S dev_S.
H is a 256x256 complex matrix with |H_rc| = 1 (at least on the searched families).
"""
import torch
import numpy as np

torch.set_default_dtype(torch.float64)

from ame_core import CUTS, COMPS, NEG

PERMS = [tuple(S) + tuple(comp) for S, comp in zip(CUTS, COMPS)]
ID = torch.eye(NEG, dtype=torch.complex128)
I256 = ID / NEG


def as_torch(H):
    if isinstance(H, torch.Tensor):
        return H
    return torch.tensor(np.asarray(H), dtype=torch.complex128)


def devs_from_H(H):
    """H: (256,256) complex tensor. Returns (35,) real tensor of deviations."""
    T = H / 256.0
    A = T.reshape((4,) * 8)
    Ms = torch.stack([A.permute(p).reshape(NEG, NEG) for p in PERMS])
    R = Ms @ Ms.conj().transpose(-1, -2) - I256
    return (R.abs() ** 2).sum(dim=(1, 2))


def loss_from_H(H):
    return devs_from_H(H).sum()


def H_diag_phases(base, alpha, beta):
    """base: constant complex (256,256) with |base|=1; alpha,beta real (256,)."""
    return torch.exp(1j * alpha)[:, None] * base * torch.exp(1j * beta)[None, :]


def optimize_phases(base, alpha0=None, beta0=None, steps=500, lr=0.05,
                    print_every=100, log=print, seed=0, betas=(0.9, 0.999)):
    """Adam on 512 diagonal phases around a fixed unit-modulus base matrix.
    Returns dict with alpha,beta (numpy), loss, good count, history."""
    base_t = as_torch(base)
    g = torch.Generator().manual_seed(seed)
    if alpha0 is None:
        alpha0 = torch.zeros(256, dtype=torch.float64)
    else:
        alpha0 = torch.as_tensor(np.asarray(alpha0), dtype=torch.float64)
    if beta0 is None:
        beta0 = torch.zeros(256, dtype=torch.float64)
    else:
        beta0 = torch.as_tensor(np.asarray(beta0), dtype=torch.float64)
    alpha = alpha0.clone().requires_grad_(True)
    beta = beta0.clone().requires_grad_(True)
    opt = torch.optim.Adam([alpha, beta], lr=lr, betas=betas)
    hist = []
    for it in range(1, steps + 1):
        opt.zero_grad()
        H = H_diag_phases(base_t, alpha, beta)
        devs = devs_from_H(H)
        loss = devs.sum()
        loss.backward()
        opt.step()
        if it % print_every == 0 or it == 1:
            with torch.no_grad():
                dv = devs.detach().numpy()
            ng = int((dv < 1e-9).sum())
            hist.append((it, float(loss.item()), ng))
            log(f"    it {it:5d} loss {loss.item():.8f} ({256*loss.item():.3f}/256) "
                f"good {ng}/35 min {dv.min():.2e}")
    with torch.no_grad():
        H = H_diag_phases(base_t, alpha, beta)
        dv = devs_from_H(H).numpy()
    return dict(alpha=alpha.detach().numpy(), beta=beta.detach().numpy(),
                H=H.detach().numpy(), devs=dv, loss=float(dv.sum()),
                good=int((dv < 1e-9).sum()), history=hist)
