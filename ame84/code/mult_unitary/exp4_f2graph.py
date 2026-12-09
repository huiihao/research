import numpy as np, itertools, time, sys
sys.path.insert(0, r'D:\lefttosolve\agents\mult_unitary')
from ame_lib import CUTS

# For a Z4 quadratic phase f = sum_{i<j} c_ij x_i x_j (x_i in Z4), a 4|4 cut is
# perfect iff the 4x4 block C[S,S^c] is invertible mod 4, which holds iff its
# mod-2 reduction (the adjacency block of an F2 graph on 8 vertices) is invertible.
# So the good-cut count is a function of an 8-vertex graph over F2.

PAIRS = list(itertools.combinations(range(8), 2))
PIDX = {p: k for k, p in enumerate(PAIRS)}

def graph_from_edges(bits):
    A = np.zeros((8, 8), dtype=np.uint8)
    for k, (i, j) in enumerate(PAIRS):
        if bits >> k & 1:
            A[i, j] = A[j, i] = 1
    return A

def det2_4(m):
    """det over F2 of a 4x4 matrix given as list of 4 row-bitmasks."""
    rows = list(m)
    rank = 0
    for col in range(4):
        piv = -1
        for r in range(rank, 4):
            if rows[r] >> col & 1:
                piv = r; break
        if piv < 0:
            return 0
        rows[rank], rows[piv] = rows[piv], rows[rank]
        for r in range(4):
            if r != rank and (rows[r] >> col & 1):
                rows[r] ^= rows[rank]
        rank += 1
    return 1

def good_count_bits(bits):
    A = graph_from_edges(bits)
    g = 0
    for S in CUTS:
        comp = [k for k in range(8) if k not in S]
        m = []
        for i in S:
            row = 0
            for c, j in enumerate(comp):
                row |= int(A[i, j]) << c
            m.append(row)
        g += det2_4(m)
    return g

# precompute, per cut, the edge-bit masks of the 16 cross edges
CUT_EDGE_MASKS = []
for S in CUTS:
    comp = [k for k in range(8) if k not in S]
    masks = []
    for i in S:
        for j in comp:
            masks.append(1 << PIDX[(min(i, j), max(i, j))])
    CUT_EDGE_MASKS.append(masks)

def good_count_fast(bits, cut_edges=CUT_EDGE_MASKS):
    g = 0
    for masks in cut_edges:
        # build the 4x4 submatrix from the 16 selected edge bits
        m = [0, 0, 0, 0]
        for k, mk in enumerate(masks):
            if bits & mk:
                m[k >> 2] |= 1 << (k & 3)
        g += det2_4(m)
    return g

# validate fast vs slow
for _ in range(20):
    b = int(np.random.default_rng(_).integers(0, 2**28))
    assert good_count_bits(b) == good_count_fast(b)
print("fast evaluator validated", flush=True)

t0 = time.time()
rng = np.random.default_rng(0)
best = (0, 0)
counts = {}
for restart in range(40):
    bits = int(rng.integers(0, 2**28))
    cur = good_count_fast(bits)
    T = 2.0
    for step in range(3000):
        k = int(rng.integers(0, 28))
        nb = bits ^ (1 << k)
        g = good_count_fast(nb)
        if g >= cur or rng.random() < np.exp((g - cur) / max(T, 1e-3)):
            bits, cur = nb, g
        T *= 0.999
        if cur > best[0]:
            best = (cur, bits)
            print(f"restart {restart} step {step}: new best {cur}/35", flush=True)
    counts[cur] = counts.get(cur, 0) + 1
print("best", best[0], "/35  best bits", best[1], flush=True)
print("final-count distribution", counts, flush=True)
print(f"time {time.time()-t0:.1f}s")
