"""Validate torch autograd against finite differences at generic points."""
import numpy as np
import torch
import torch_loss as TL
from ame_core import H_bichar, devs_H, loss_of

rng = np.random.default_rng(3)
# generic unit-modulus matrix (not Hadamard): large devs, clean FD
theta = rng.uniform(0, 2 * np.pi, (256, 256))
H = np.exp(1j * theta)
dv = devs_H(H)
print("generic H: sumdev", dv.sum())

base = torch.tensor(H, dtype=torch.complex128)
a0 = rng.uniform(0, 2 * np.pi, 256)
b0 = rng.uniform(0, 2 * np.pi, 256)
a = torch.tensor(a0, dtype=torch.float64, requires_grad=True)
b = torch.tensor(b0, dtype=torch.float64, requires_grad=True)
loss = TL.loss_from_H(TL.H_diag_phases(base, a, b))
loss.backward()
print("generic point loss", float(loss), "grad norms", a.grad.norm().item(),
      b.grad.norm().item())


def loss_np(alpha, beta):
    Hh = np.exp(1j * alpha)[:, None] * H * np.exp(1j * beta)[None, :]
    return loss_of(Hh)


eps = 1e-6
for k in [0, 7, 200]:
    ap = a0.copy(); ap[k] += eps
    am = a0.copy(); am[k] -= eps
    fd = (loss_np(ap, b0) - loss_np(am, b0)) / (2 * eps)
    print(f" generic alpha[{k}]: autograd {a.grad[k].item():.8f}  fd {fd:.8f}  "
          f"rel {abs(a.grad[k].item()-fd)/max(1e-14,abs(fd)):.2e}")
for k in [3, 100]:
    bp = b0.copy(); bp[k] += eps
    bm = b0.copy(); bm[k] -= eps
    fd = (loss_np(a0, bp) - loss_np(a0, bm)) / (2 * eps)
    print(f" generic beta[{k}]: autograd {b.grad[k].item():.8f}  fd {fd:.8f}  "
          f"rel {abs(b.grad[k].item()-fd)/max(1e-14,abs(fd)):.2e}")

# J+I bichar point (Hadamard, 28 good cuts)
C = np.ones((4, 4), dtype=np.int64) - np.eye(4, dtype=np.int64)
Hj, Ej = H_bichar(C)
dvj = devs_H(Hj)
print("\nJ+I: sumdev", dvj.sum(), "good", int((dvj < 1e-9).sum()))
basej = torch.tensor(Hj, dtype=torch.complex128)
a = torch.zeros(256, dtype=torch.float64, requires_grad=True)
b = torch.zeros(256, dtype=torch.float64, requires_grad=True)
lossj = TL.loss_from_H(TL.H_diag_phases(basej, a, b))
lossj.backward()
print("J+I point loss", float(lossj), "grad norms", a.grad.norm().item(),
      b.grad.norm().item())

a0j = np.zeros(256)
for k in [0, 33, 150, 255]:
    ap = a0j.copy(); ap[k] += eps
    am = a0j.copy(); am[k] -= eps
    fd = (loss_of(np.exp(1j * ap)[:, None] * Hj) -
          loss_of(np.exp(1j * am)[:, None] * Hj)) / (2 * eps)
    print(f" J+I alpha[{k}]: autograd {a.grad[k].item():.8f}  fd {fd:.8f}  "
          f"rel {abs(a.grad[k].item()-fd)/max(1e-14,abs(fd)):.2e}")
