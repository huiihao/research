import numpy as np, itertools, sys, time
sys.path.insert(0, r'D:\lefttosolve\agents\mult_unitary')
from ame_lib import *

def compositions(n):
    if n == 0:
        yield ()
        return
    for first in range(1, n + 1):
        for rest in compositions(n - first):
            yield (first,) + rest

def block_dft(k):
    m = 1 << k
    w = np.exp(2j * np.pi / m)
    x = np.arange(m)
    return (w ** (x[:, None] * x[None, :])) / np.sqrt(m)

t0 = time.time()
res = []
for comp in compositions(8):
    U = np.ones((1, 1), dtype=complex)
    for k in comp:
        U = np.kron(U, block_dft(k))
    # U has entries of modulus 1/16 (since product of 1/sqrt(2^k) = 1/16); state T = U/16
    T = (U / 16.0).reshape((4,) * 8)
    d = devs_T(T)
    g = int((d < 1e-10).sum())
    res.append((g, d.sum(), comp))
    if g > 8:
        print(f"composition {comp}: good {g}/35 sumdev {d.sum():.4f} ***", flush=True)
res.sort(key=lambda r: (-r[0], r[1]))
print("Top compositions by good cuts:")
for g, s, comp in res[:15]:
    print(f"  comp {str(comp):30s} good {g:2d}/35 sumdev {s:.4f}", flush=True)
from collections import Counter
print("distribution of good counts:", dict(Counter(r[0] for r in res)))
print(f"time {time.time()-t0:.1f}s")
