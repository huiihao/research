"""Which families contain the J+I state?  Local geometry at J+I / best lift."""
import numpy as np
import torch
import torch_loss as TL
from ame_core import (H_dft, H_sylvester, H_tensor_f4, H_bichar, devs_H,
                      devs_T, loss_of, CUTS, exponent_from_H)

C = np.ones((4, 4), dtype=np.int64) - np.eye(4, dtype=np.int64)
Hji, Eji = H_bichar(C)
Cb = np.array([[2, 3, 3, 3], [1, 2, 3, 1], [1, 1, 2, 3], [3, 1, 3, 2]])
Hbest, Ebest = H_bichar(Cb)


def rank1_residual(A, B, tol=1e-8):
    """Return residual of A*conj(B) being rank one (outer product)."""
    M = np.asarray(A) * np.conj(np.asarray(B))
    M = M / M[0, 0]
    res = np.max(np.abs(M - np.outer(M[:, 0], M[0, :])))
    return res


print("rank-1 (diagonal equivalence) residuals:")
Hd, _ = H_dft(256)
Hf, _ = H_tensor_f4()
Hs = H_sylvester()
pairs = [("syl vs JI", Hs, Hji), ("tensorF4 vs JI", Hf, Hji),
         ("F256 vs JI", Hd, Hji), ("syl vs tensorF4", Hs, Hf),
         ("syl vs F256", Hs, Hd)]
for nm, A, B in pairs:
    print(f"  {nm:18s}: {rank1_residual(A, B):.3e}")

# 4x4 diagonal equivalence H4 vs F4
H4 = np.array([[1, 1, 1, 1], [1, -1, 1, -1], [1, 1, -1, -1], [1, -1, -1, 1]], float)
F4 = np.array([[1j ** (a * b) for b in range(4)] for a in range(4)])
print(f"  4x4 H4 vs F4       : {rank1_residual(H4, F4):.3e}")

# gradient at J+I and at the best lift
for nm, H in [("J+I(0/1 lift)", Hji), ("best lift 3J-I", Hbest)]:
    d = devs_H(H)
    base = torch.tensor(H, dtype=torch.complex128)
    a = torch.zeros(256, dtype=torch.float64, requires_grad=True)
    b = torch.zeros(256, dtype=torch.float64, requires_grad=True)
    L = TL.loss_from_H(TL.H_diag_phases(base, a, b))
    L.backward()
    print(f"{nm}: loss {d.sum():.6f} good {(d<1e-9).sum()} "
          f"grad {a.grad.norm():.2e} {b.grad.norm():.2e}")

# effect of a large random row phase at J+I
rng = np.random.default_rng(11)
for scale in [0.01, 0.1, 0.5, 1.0, 3.0]:
    a = rng.normal(0, scale, 256)
    b = rng.normal(0, scale, 256)
    Hp = np.exp(1j * a)[:, None] * Hji * np.exp(1j * b)[None, :]
    d = devs_H(Hp)
    print(f"random phase perturb scale {scale}: loss {d.sum():.6f} "
          f"({256*d.sum():.2f}/256) good {(d<1e-9).sum()}")
