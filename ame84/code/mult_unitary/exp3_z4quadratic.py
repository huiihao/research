import numpy as np, itertools, time, sys
sys.path.insert(0, r'D:\lefttosolve\agents\mult_unitary')
from ame_lib import CUTS

# Z4 quadratic-phase states: psi(x) = i^{f(x)}/256, f(x) = sum_{i<=j} c_ij x_i x_j mod 4.
# A 4|4 cut S is perfect iff the off-diagonal block C[S, S^c] is invertible over Z4.
# We search symmetric off-diagonal matrices C (8x8 over Z4) maximizing good cuts.

def good_count(M):
    M = np.asarray(M) % 4
    g = 0
    good = []
    for S in CUTS:
        comp = [k for k in range(8) if k not in S]
        B = M[np.ix_(list(S), comp)]           # 4x4 over Z4
        # invertible over Z4 iff det is odd
        d = int(round(np.linalg.det(B.astype(float)))) % 4
        if d % 2 == 1:
            g += 1; good.append(S)
    return g, good

rng = np.random.default_rng(0)
V = np.array(list(itertools.combinations(range(8), 2)))   # 28 pairs
def rand_M():
    M = np.zeros((8, 8), dtype=int)
    vals = rng.integers(0, 4, len(V))
    for (i, j), v in zip(V, vals):
        M[i, j] = M[j, i] = v
    return M

def hill(M, steps=4000):
    cur, _ = good_count(M); best = (cur, M.copy())
    for s in range(steps):
        k = rng.integers(0, len(V)); i, j = V[k]
        old = M[i, j]
        M[i, j] = M[j, i] = rng.integers(0, 4)
        g, _ = good_count(M)
        if g >= cur:
            cur = g
            if g > best[0]:
                best = (g, M.copy())
        else:
            M[i, j] = M[j, i] = old
    return best

t0 = time.time()
best = (0, None)
for restart in range(30):
    M = rand_M()
    g0, _ = good_count(M)
    g, M = hill(M, 2000)
    if g > best[0]:
        best = (g, M.copy())
        print(f"restart {restart}: start {g0} -> {g} NEW BEST", flush=True)
    elif restart % 5 == 0:
        print(f"restart {restart}: start {g0} -> {g} (best {best[0]})", flush=True)
print("best good cuts:", best[0], "of 35", flush=True)
M = best[1]
g, good = good_count(M)
print("good list:", good, flush=True)
print("M =", M.tolist(), flush=True)
# F4-like near state for comparison: the jiyong-style max for Z4 with 34?
print(f"time {time.time()-t0:.1f}s")
