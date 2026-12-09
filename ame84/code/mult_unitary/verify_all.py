import numpy as np, itertools, sys, time
sys.path.insert(0, r'D:\lefttosolve\agents\mult_unitary')
from ame_lib import *

t0 = time.time()
print("CONSOLIDATED VERIFICATION", flush=True)

# ---------- 1. exact flat-state checks ----------
x = np.arange(256, dtype=np.int64)
E = (x[:, None] * x[None, :]) % 256
good = exact_good_cuts(E.reshape((4,) * 8))
print(f"[1] DFT_256 exact perfect cuts: {len(good)}/35 -> {good}", flush=True)

X = digits()
DOT = (X @ X.T) % 4
good2 = exact_good_cuts(((64 * DOT) % 256).reshape((4,) * 8))
print(f"[2] tensor DFT4 exact perfect cuts: {len(good2)}/35 -> {good2}", flush=True)

# cube Q3 quadratic Z4 state: exponent from adjacency over Z4
A = np.zeros((8, 8), dtype=np.int64)
for v in range(8):
    for b in range(3):
        w = v ^ (1 << b); A[v, w] = A[w, v] = 1
xs = np.array(list(itertools.product(range(4), repeat=8)), dtype=np.int64)
Q = np.zeros(len(xs), dtype=np.int64)
for i in range(8):
    for j in range(i + 1, 8):
        Q += A[i, j] * xs[:, i] * xs[:, j]
Q %= 4
Tcube = (1j ** Q).reshape((4,) * 8) / 256.0
d = devs_T(Tcube)
numerical_good = [CUTS[i] for i in range(35) if d[i] < 1e-10]
print(f"[3] cube Q3 Z4 graph state: numerical perfect cuts {len(numerical_good)}/35, maxdev {d.max():.4f}", flush=True)
good3 = exact_good_cuts(((64 * Q) % 256).reshape((4,) * 8))
print(f"    exact perfect cuts: {len(good3)}/35 (agrees: {good3 == numerical_good})", flush=True)

# ---------- 2. LU-minimal-support exclusion checks ----------
F = np.array([[1j ** (a * b) for b in range(4)] for a in range(4)]) / 2.0
F4 = np.kron(np.kron(F, F), np.kron(F, F))          # 256x256 unitary, entries modulus 1/16
pi = np.random.default_rng(0).permutation(256)
T = (F4[pi, :] / 16.0).reshape((4,) * 8)             # P F4^{otimes 4} state, amplitude 1/256
Tp = (T.reshape(256, 256) @ F4.conj().T) * 16.0       # (I x F^dag)|psi> * 16
print(f"[4] P F4^t4 state: perfect cuts {sum(devs_T(T) < 1e-10)}/35; "
      f"support of LU-image = {(np.abs(Tp) > 1e-9).sum()} (exact zeros: {np.abs(Tp[np.abs(Tp)<1e-9]).max():.1e}), "
      f"max amplitude {np.abs(Tp).max():.4f}", flush=True)

# diagonal minimal-support state from a unimodular vector: support 256
dvec = np.exp(2j * np.pi * np.random.default_rng(1).integers(0, 4, 256) / 4)
Tdiag = np.zeros((256, 256), dtype=complex); Tdiag[np.arange(256), np.arange(256)] = dvec
Tdiag = Tdiag / 16.0
print(f"[5] diagonal state support {int((np.abs(Tdiag)>0).sum())}; perfect cuts {sum(devs_T(Tdiag.reshape((4,)*8)) < 1e-10)}/35", flush=True)

# ---------- 3. two-block product ----------
T2 = state_product_blocks([0, 1, 2, 3], [4, 5, 6, 7])
print(f"[6] AME(4,4) x AME(4,4): perfect cuts {sum(devs_T(T2) < 1e-10)}/35, support {int((np.abs(T2)>0).sum())}", flush=True)

print(f"done {time.time()-t0:.1f}s", flush=True)
