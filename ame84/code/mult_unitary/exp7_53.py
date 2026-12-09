import numpy as np, itertools, sys, time
sys.path.insert(0, r'D:\lefttosolve\agents\mult_unitary')
from ame_lib import devs_T, CUTS

# ---------------------------------------------------------------
# 5+3 surviving candidate:
#   V = 64-dim 4-uniform subspace of (C^4)^{otimes 5} = 10 qubits.
#   Construction: isotropic subspace L = {v(a) = (M_1 a,...,M_5 a), a in F2^4}
#   of the 10-qubit Pauli symplectic space, with each M_q invertible (=> every
#   nonzero stabilizer element has full support on all 5 ququarts => 4-uniform).
#   Izotropy: sum_q M_q^T J M_q = 0.
#   |psi> = sum_{a=0..63} |v_a> |a>;  {v_a} any ONB of V, |a> ancilla basis.
#   Cuts with 4 V-parties are automatically perfect; the 30 cuts mixing ancilla
#   depend on the 64x64 purification unitary U.
# ---------------------------------------------------------------

NQ = 10
DIM = 1 << NQ
J2 = np.array([[0, 0, 1, 0], [0, 0, 0, 1], [1, 0, 0, 0], [0, 1, 0, 0]], dtype=np.uint8)  # ququart symplectic

def mat_mul_mod2(A, B):
    return (A.astype(np.uint8) @ B.astype(np.uint8)) % 2

def rank_mod2(M):
    """Gaussian elimination over F2; returns rank."""
    A = np.array(M, dtype=np.uint8) % 2
    rows, cols = A.shape
    r = 0
    for c in range(cols):
        piv = None
        for i in range(r, rows):
            if A[i, c]:
                piv = i; break
        if piv is None:
            continue
        A[[r, piv]] = A[[piv, r]]
        for i in range(rows):
            if i != r and A[i, c]:
                A[i] ^= A[r]
        r += 1
        if r == rows:
            break
    return r

def invertible_mod2(M):
    return rank_mod2(M) == 4

rng = np.random.default_rng(1)

def symplectic_bilinear(M):
    return mat_mul_mod2(mat_mul_mod2(M.T, J2), M) % 2

def is_nondegenerate(A):
    return rank_mod2(A) == 4

# find M_1..M_5 invertible with sum M_q^T J M_q = 0
while True:
    Ms = [rng.integers(0, 2, (4, 4)).astype(np.uint8) for _ in range(4)]
    if not all(invertible_mod2(M) for M in Ms):
        continue
    Q = np.zeros((4, 4), dtype=np.uint8)
    for M in Ms:
        Q ^= symplectic_bilinear(M)
    if not is_nondegenerate(Q):
        continue
    # need A invertible with A^T J A = Q.  If Q = S^T J S then A = S.
    # Find S by solving: Q is nondegenerate alternating; all nondegenerate
    # alternating forms on F2^4 are equivalent, find S by brute force over GL(4,2).
    found = None
    for trial in range(200000):
        S = rng.integers(0, 2, (4, 4)).astype(np.uint8)
        if not invertible_mod2(S):
            continue
        if np.array_equal(symplectic_bilinear(S), Q):
            found = S; break
    if found is None:
        continue
    Ms.append(found)
    break
print("M_q built, isotropy check:",
      np.array_equal(sum((symplectic_bilinear(M) for M in Ms), np.zeros((4,4),dtype=np.uint8)) % 2,
                     np.zeros((4,4),dtype=np.uint8)), flush=True)

# build the 4 stabilizer generators as 20-bit (x,z): for a = e_j, ququart q gets (x_q,z_q)=M_q e_j
# (x_q,z_q) is a 4-bit vector: first two bits -> x, last two -> z
def generators_from_Ms(Ms):
    gens = []
    for j in range(4):
        x = 0; z = 0
        for q, M in enumerate(Ms):
            v = M[:, j] % 2   # column j: (x1,x2,z1,z2)
            xq = int(v[0]) | (int(v[1]) << 1)
            zq = int(v[2]) | (int(v[3]) << 1)
            x |= xq << (2 * q)
            z |= zq << (2 * q)
        gens.append((x, z))
    return gens

gens = generators_from_Ms(Ms)
print("generators (x,z):", gens, flush=True)
def comm(x1,z1,x2,z2):
    return ((x1 & z2).bit_count() + (x2 & z1).bit_count()) % 2 == 0
for i in range(4):
    for j in range(i+1,4):
        assert comm(gens[i][0],gens[i][1],gens[j][0],gens[j][1]), "noncommuting"
print("generators commute", flush=True)

def full_support(x, z):
    for q in range(5):
        b = 2*q
        if ((x>>b)&1)==0 and ((x>>(b+1))&1)==0 and ((z>>b)&1)==0 and ((z>>(b+1))&1)==0:
            return False
    return True
# check all 15 nontrivial group elements have full support
ok = True
for a in range(1,16):
    x = 0; z = 0
    for j in range(4):
        if (a>>j)&1:
            x ^= gens[j][0]; z ^= gens[j][1]
    if not full_support(x,z):
        ok = False; print("bad group element", a, (x,z))
print("all nonzero stabilizer elements have full ququart support:", ok, flush=True)

# --- build the projector P_V = (1/16) prod_j (I + g_j) via row ops ---
IDX = np.arange(DIM)
PC = np.array([bin(i).count("1") for i in range(DIM)], dtype=np.int64)
def apply_left(g, M):
    """return g @ M for Pauli g = Hermitian i^{x.z} X^x Z^z (action |b> -> c (-1)^{z.b}|b xor x>)."""
    x, z = g
    c = 1j ** ((x & z).bit_count() % 4)
    sign = np.where((PC[IDX & z] & 1) == 0, 1.0, -1.0) * c
    out = np.empty_like(M)
    out[IDX] = sign[:, None] * M[IDX ^ x]
    return out

t0 = time.time()
Mproj = np.eye(DIM, dtype=complex)
for g in gens:
    Mproj = Mproj + apply_left(g, Mproj)
Mproj /= 16.0
print("projector: trace", np.trace(Mproj).real, " rank", np.linalg.matrix_rank(Mproj, tol=1e-8),
      f"({time.time()-t0:.1f}s)", flush=True)
# verify projector: P^2 = P, Hermitian
print("  ||P^2-P||", np.linalg.norm(Mproj @ Mproj - Mproj), " ||P-P^dag||", np.linalg.norm(Mproj - Mproj.conj().T), flush=True)

# orthonormal basis of V via eigendecomposition (rank 64)
evals, evecs = np.linalg.eigh(Mproj)
sel = evals > 0.5
print("  selected eigenvectors:", int(sel.sum()), flush=True)
B = evecs[:, sel]     # 1024 x 64

def make_state(Uanc):
    # |psi> = (1/8) sum_a |v_a> |a>, with {v_a} ONB of V  => norm 1
    return (B @ Uanc / 8.0).reshape((4,) * 8)

def score(T):
    d = devs_T(np.asarray(T))
    return int((d < 1e-10).sum()), float(d.sum()), float(d.max())

print("\n--- tests ---", flush=True)
# 1) canonical basis U = I
T = make_state(np.eye(64, dtype=complex))
g, s, m = score(T)
print(f"U = I: good {g}/35 sumdev {s:.5f} maxdev {m:.4f}", flush=True)
# list the good cuts
d = devs_T(T)
print("  good cuts:", [CUTS[i] for i in range(35) if d[i] < 1e-10], flush=True)
# which cut types are good?  V-parties = 0..4, ancilla = 5..7
print("  cut type counts (good):", flush=True)
from collections import Counter
print("   ", Counter((sum(1 for p in CUTS[i] if p < 5), sum(1 for p in CUTS[i] if p >= 5)) for i in range(35) if d[i] < 1e-10), flush=True)
print("  total cut types:", Counter((sum(1 for p in CUTS[i] if p < 5), sum(1 for p in CUTS[i] if p >= 5)) for i in range(35)), flush=True)

# 2) random purifications
best = (-1, 1e9, None)
for seed in range(10):
    r = np.random.default_rng(100 + seed)
    R = r.normal(size=(64, 64)) + 1j * r.normal(size=(64, 64))
    Q, _ = np.linalg.qr(R)
    T = make_state(Q)
    g, s, m = score(T)
    if (g, -s) > (best[0], -best[1]):
        best = (g, s, Q.copy())
    print(f"random U seed {seed}: good {g}/35 sumdev {s:.5f} maxdev {m:.4f}", flush=True)
print("best random:", best[0], "/35 sumdev", best[1], flush=True)
np.save(r'D:\lefttosolve\agents\mult_unitary\s53_B.npy', B)
np.save(r'D:\lefttosolve\agents\mult_unitary\s53_bestU.npy', best[2])
print("saved B, bestU", flush=True)
