import numpy as np, itertools, sys
sys.path.insert(0, r'D:\lefttosolve\agents\mult_unitary')
from ame_lib import CUTS, devs_T, good_cuts_T
import exp4_f2graph as G

# 1) validate the reduction: Z4 quadratic state from an 8x8 integer matrix M (mod 4)
def z4_state(M):
    X = G.graph_from_edges(0)  # dummy
    x = np.array(list(itertools.product(range(4), repeat=8)), dtype=np.int64)  # 65536 x 8
    E = np.zeros(len(x), dtype=np.int64)
    M = np.asarray(M) % 4
    for i in range(8):
        for j in range(i+1, 8):
            E += M[i, j] * x[:, i] * x[:, j]
    E %= 4
    return (1j ** E).reshape((4,)*8) / 256.0

Mexp3 = np.array([[0,1,3,0,3,3,1,0],[1,0,0,2,1,3,1,1],[3,0,0,3,3,2,2,3],[0,2,3,0,1,1,0,3],
                  [3,1,3,1,0,1,2,3],[3,3,2,1,1,0,1,0],[1,1,2,0,2,1,0,0],[0,1,3,3,3,0,0,0]])
T = z4_state(Mexp3)
good, d = good_cuts_T(T)
print("Z4 quadratic state from exp3 M: numerical good cuts", len(good))
print("good:", good)
print("maxdev", d.max(), "sumdev", d.sum())
# graph from parity
A = (Mexp3 % 2)
print("parity graph adjacency:")
print(A)
# verify A blocks invertible for the numerical good cuts
for S in CUTS:
    comp = [k for k in range(8) if k not in S]
    B = A[np.ix_(list(S), comp)]
    det = int(round(np.linalg.det(B.astype(float)))) % 2 if B.size else 0
    if det != (1 if S in good else 0):
        print("MISMATCH", S, det, S in good)
print("reduction check done")

# 2) the best F2 graph found by SA
bits = 226863049
A = G.graph_from_edges(bits)
print("\nbest-F2 adjacency:")
print(A)
for S in CUTS:
    comp = [k for k in range(8) if k not in S]
    m = []
    for i in S:
        row = 0
        for c, j in enumerate(comp):
            row |= int(A[i, j]) << c
        m.append(row)
    pass
gc = G.good_count_fast(bits)
print("fast good count", gc)
bad = []
for k, S in enumerate(CUTS):
    comp = [k2 for k2 in range(8) if k2 not in S]
    m = []
    for i in S:
        row = 0
        for c, j in enumerate(comp):
            row |= int(A[i, j]) << c
        m.append(row)
    if not G.det2_4(m):
        bad.append(S)
print("bad cuts:", bad)

# 3) catalogue of structured 8-vertex graphs
def edges_to_bits(edges):
    b = 0
    for (i, j) in edges:
        b |= 1 << G.PIDX[(min(i,j), max(i,j))]
    return b
catalogue = {}
catalogue['empty'] = []
catalogue['complete K8'] = [(i,j) for i in range(8) for j in range(i+1,8)]
catalogue['cycle C8'] = [(i,(i+1)%8) for i in range(8)]
catalogue['K44'] = [(i, 4+j) for i in range(4) for j in range(4)]
catalogue['cube Q3'] = [(i, i^(1<<b)) for i in range(8) for b in range(3) if i < (i^(1<<b))]
catalogue['path'] = [(i,i+1) for i in range(7)]
catalogue['matching 4'] = [(0,1),(2,3),(4,5),(6,7)]
catalogue['cycle w/ chords'] = [(i,(i+1)%8) for i in range(8)] + [(i,(i+2)%8) for i in range(0,8,2)]
for nm, e in catalogue.items():
    print(f"{nm:20s} good {G.good_count_fast(edges_to_bits(e))}/35")
