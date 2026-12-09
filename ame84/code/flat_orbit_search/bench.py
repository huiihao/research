"""Sanity checks + speed benchmark for the flat-Hadamard AME(8,4) metric."""
import time
import numpy as np
from ame_core import (CUTS, COMPS, devs_H, good_count, loss_of, H_dft,
                      H_sylvester, H_tensor_f4, H_bichar, exact_good_cuts_E,
                      exponent_from_H, TOL_GOOD)


def det2(M):
    M = np.asarray(M) % 2
    n = M.shape[0]
    A = M.copy()
    det = 1
    for i in range(n):
        piv = None
        for r in range(i, n):
            if A[r, i]:
                piv = r
                break
        if piv is None:
            return 0
        if piv != i:
            A[[i, piv]] = A[[piv, i]]
            det = -det
        for r in range(i + 1, n):
            if A[r, i]:
                A[r] ^= A[i]
    return int(det % 2)


def bichar_good_analytic(C):
    """Exact good-cut criterion for H = i^{a^T C a'} (pure bichar, no phases).
    Returns boolean array over CUTS (representative k=3 handled via complement)."""
    C2 = np.asarray(C) % 2
    good = np.zeros(len(CUTS), dtype=bool)
    for idx, (S, comp) in enumerate(zip(CUTS, COMPS)):
        k = sum(1 for i in S if i < 4)
        if k in (0, 4):
            ok = det2(C2) == 1
        elif k == 2:
            R = [i for i in S if i < 4]
            T = [p - 4 for p in S if p >= 4]
            Rc = [i for i in range(4) if i not in R]
            Tc = [j for j in range(4) if j not in T]
            ok = det2(C2[np.ix_(Rc, T)]) == 1 and det2(C2[np.ix_(R, Tc)]) == 1
        else:  # k == 1 or 3: use the k=1 side
            S1 = S if k == 1 else comp
            i0 = [i for i in S1 if i < 4][0]
            T = [p - 4 for p in S1 if p >= 4]
            j0 = [j for j in range(4) if j not in T][0]
            rows = [i for i in range(4) if i != i0]
            cols = [j for j in range(4) if j != j0]
            ok = C2[i0, j0] == 1 and det2(C2[np.ix_(rows, cols)]) == 1
        good[idx] = ok
    return good


print("=" * 70)
print("Sanity checks")
print("=" * 70)

t0 = time.time()
H, E = H_dft(256)
g, d = good_count(H)
print(f"DFT256: good {g}/35  sumdev {d.sum():.6f} = {256*d.sum():.2f}/256  "
      f"max {d.max():.6f}  [{time.time()-t0:.2f}s]")
assert g == 8, g

t0 = time.time()
Hs = H_sylvester()
g, d = good_count(Hs)
print(f"Sylvester H2^8: good {g}/35  sumdev {d.sum():.6f} = {256*d.sum():.2f}/256  "
      f"max {d.max():.6f}  [{time.time()-t0:.2f}s]")
assert g == 8, g

t0 = time.time()
Hf, Ef = H_tensor_f4()
g, d = good_count(Hf)
print(f"Tensor DFT4: good {g}/35  sumdev {d.sum():.6f} = {256*d.sum():.2f}/256  "
      f"max {d.max():.6f}  [{time.time()-t0:.2f}s]")

# analytic bichar criterion vs numerical metric
rng = np.random.default_rng(1)
for trial in range(4):
    while True:
        C = rng.integers(0, 4, (4, 4))
        if det2(C) == 1:
            break
    Hc, Ec = H_bichar(C)
    gnum, dnum = good_count(Hc)
    gana = bichar_good_analytic(C)
    same = np.array_equal(dnum < TOL_GOOD, gana)
    print(f"random C invertible mod4 (#{trial}): numeric good {gnum}, "
          f"analytic good {gana.sum()}, match {same}, sumdev {dnum.sum():.4f}")
    if not same:
        print("  numeric good cuts:", [CUTS[i] for i in np.where(dnum < TOL_GOOD)[0]])
        print("  analytic good cuts:", [CUTS[i] for i in np.where(gana)[0]])
        raise SystemExit("analytic criterion mismatch")

# J+I special point
C = np.ones((4, 4), dtype=np.int64) - np.eye(4, dtype=np.int64)
Hj, Ej = H_bichar(C)
gj, dj = good_count(Hj)
gana = bichar_good_analytic(C)
print(f"bichar J+I: numeric good {gj}/35 analytic {gana.sum()}/35 sumdev "
      f"{dj.sum():.4f} = {256*dj.sum():.2f}/256  max {dj.max():.4f}")
print("  bad cuts:", [CUTS[i] for i in np.where(~gana)[0]])

# exact criterion cross-check on J+I and on DFT
t0 = time.time()
EW = exponent_from_H(Hj, 4)
eg = exact_good_cuts_E(EW, 4)
print(f"exact criterion (m=4) on J+I: {eg.sum()}/35, matches analytic "
      f"{np.array_equal(eg, gana)}  [{time.time()-t0:.2f}s]")
t0 = time.time()
eg2 = exact_good_cuts_E(E, 256)
print(f"exact criterion (m=256) on DFT: {eg2.sum()}/35  [{time.time()-t0:.2f}s]")

# torch benchmark
print("=" * 70)
print("Torch loss benchmark")
print("=" * 70)
import torch
import torch_loss as TL

Ht = torch.tensor(H, dtype=torch.complex128)
with torch.no_grad():
    dv = TL.devs_from_H(Ht).numpy()
dv_np = devs_H(H)
print("torch vs numpy devs max abs diff:", np.max(np.abs(dv - dv_np)))

alpha = torch.zeros(256, dtype=torch.float64, requires_grad=True)
beta = torch.zeros(256, dtype=torch.float64, requires_grad=True)
base_t = torch.tensor(H, dtype=torch.complex128)
t0 = time.time()
for it in range(5):
    alpha.grad = None
    beta.grad = None
    Hh = TL.H_diag_phases(base_t, alpha, beta)
    loss = TL.loss_from_H(Hh)
    loss.backward()
print(f"torch forward+backward: {(time.time()-t0)/5:.3f} s/step, loss "
      f"{loss.item():.6f}, grad norms {alpha.grad.norm():.4e} {beta.grad.norm():.4e}")

# finite-difference gradient check on a few coordinates (base = random-phase DFT)
rng = np.random.default_rng(7)
a0 = rng.uniform(0, 2 * np.pi, 256)
b0 = rng.uniform(0, 2 * np.pi, 256)
base = np.exp(1j * (a0[:, None] + b0[None, :])) * H
a = torch.tensor(a0, dtype=torch.float64, requires_grad=True)
b = torch.tensor(b0, dtype=torch.float64, requires_grad=True)
base_t = torch.tensor(base, dtype=torch.complex128)
loss = TL.loss_from_H(TL.H_diag_phases(base_t, a, b))
loss.backward()
g = a.grad.clone()
eps = 1e-6
for k in [0, 5, 100]:
    ap = a0.copy(); ap[k] += eps
    lp = loss_of(np.exp(1j * (ap[:, None] + b0[None, :])) * H)
    am = a0.copy(); am[k] -= eps
    lm = loss_of(np.exp(1j * (am[:, None] + b0[None, :])) * H)
    fd = (lp - lm) / (2 * eps)
    print(f"  grad check alpha[{k}]: autograd {g[k].item():.6e} fd {fd:.6e} "
          f"relerr {abs(g[k].item()-fd)/max(1e-12,abs(fd)):.2e}")
print("bench done")
