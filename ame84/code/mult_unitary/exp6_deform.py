import numpy as np, itertools, sys, time
sys.path.insert(0, r'D:\lefttosolve\agents\mult_unitary')
from ame_lib import *

import importlib.util
spec = importlib.util.spec_from_file_location("af", r"D:\lefttosolve\oma-research\ame_fullopt.py")
af = importlib.util.module_from_spec(spec); spec.loader.exec_module(af)
Tj = af.build_jiyong().reshape(-1)
f = np.round((1 - 256 * Tj.real) / 2).astype(np.int64)   # jiyong sign exponent in {0,1}
assert np.allclose(Tj, ((-1.0) ** f) / 256.0)
print("jiyong base good cuts:", sum(devs_T((((-1.0)**f)/256.0).reshape((4,)*8)) < 1e-10), flush=True)

X = np.array(list(itertools.product(range(4), repeat=8)), dtype=np.int64)  # 65536 x 8
roots = np.exp(2j * np.pi * np.arange(256) / 256.0)
E0 = (128 * f) % 256

def eval_E(E):
    T = (roots[E % 256]).reshape((4,)*8) / 256.0
    d = devs_T(T)
    return int((d < 1e-10).sum()), float(d.sum())

monomials = []
for i in range(8):
    for j in range(i+1, 8):
        for k in range(j+1, 8):
            monomials.append((f"x{i}x{j}x{k}", (X[:, i] * X[:, j] * X[:, k]) % 4))
for i in range(8):
    for j in range(8):
        if i != j:
            monomials.append((f"x{i}^2x{j}", (X[:, i]**2 * X[:, j]) % 4))
for i in range(8):
    monomials.append((f"x{i}^3", (X[:, i]**3) % 4))
# quartic pure monomials
for i in range(8):
    for j in range(i+1, 8):
        for k in range(j+1, 8):
            for l in range(k+1, 8):
                monomials.append((f"x{i}x{j}x{k}x{l}", (X[:, i]*X[:, j]*X[:, k]*X[:, l]) % 4))
print("monomials:", len(monomials), flush=True)

t0 = time.time()
best = []
for name, m in monomials:
    for c in (1, 2, 3):
        g, s = eval_E(E0 + 64 * c * m)
        best.append((g, s, name, c))
    if time.time() - t0 > 240:
        print("time cap reached", flush=True); break
best.sort(key=lambda r: (-r[0], r[1]))
print("TOP single-monomial deformations of the 34/35 state:")
for g, s, nm, c in best[:20]:
    print(f"  {nm:12s} c={c} good {g:2d}/35 sumdev {s:.5f}", flush=True)
from collections import Counter
print("good-count distribution:", dict(Counter(b[0] for b in best)), flush=True)
print(f"time {time.time()-t0:.1f}s")
