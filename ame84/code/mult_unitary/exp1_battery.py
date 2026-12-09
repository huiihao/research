import numpy as np, time, itertools, sys
sys.path.insert(0, r'D:\lefttosolve\agents\mult_unitary')
from ame_lib import *

t0 = time.time()
def report(name, U, extra=""):
    # U is the 256x256 "multi-unitary matrix" with |U_{xy}| = 1/16; state tensor T = U/16
    T = mat_to_tens(np.asarray(U) / 16.0)
    good, d = good_cuts_T(T)
    print(f"{name:40s} good {len(good):2d}/35  maxdev {d.max():.3e}  sumdev {d.sum():.4f} {extra}", flush=True)
    return good, d

def report_state(name, T, extra=""):
    good, d = good_cuts_T(np.asarray(T))
    print(f"{name:40s} good {len(good):2d}/35  maxdev {d.max():.3e}  sumdev {d.sum():.4f} {extra}", flush=True)
    return good, d

print("=== Family 1: DFT_m, U[x,y]=exp(2pi i xy/m)/16, x,y in Z_256, base-4 digit parties ===")
for m in [2, 4, 8, 16, 32, 64, 128, 256]:
    good, d = report(f"DFT_m m={m}", U_dft_m(m))
    print("      good cuts:", good, flush=True)

print("\n=== Family 2: tensor DFT4 and bicharacters over Z_4^4 ===")
report("F4^{otimes 4}", U_tensor_dft4())
for Cname, C in [("I", np.eye(4, dtype=int)),
                 ("all-ones", np.ones((4,4),dtype=int)),
                 ("swap01+swap23", np.array([[0,1,0,0],[1,0,0,0],[0,0,0,1],[0,0,1,0]])),
                 ("H2-like", np.array([[1,1,0,0],[1,-1,0,0],[0,0,1,1],[0,0,1,-1]]))]:
    report(f"bichar C={Cname} (m=4)", U_bichar(C, 4))
for m in [8, 16]:
    for s in range(3):
        rng = np.random.default_rng(100 + s)
        C = rng.integers(0, m, (4, 4))
        report(f"bichar random m={m} s={s}", U_bichar(C, m))

print("\n=== Family 3: group-developed / circulant states over Z_4^4 ===")
rng = np.random.default_rng(7)
for s in range(3):
    psi = np.exp(2j * np.pi * rng.integers(0, 4, (4, 4, 4, 4)) / 4)
    report(f"group-developed random s={s}", U_group_developed(psi))
for s in range(3):
    A = rng.integers(0, 4, (4, 4))
    X = digits()
    Q = np.einsum('ai,ij,aj->a', X, A, X) % 4
    psi = np.exp(2j * np.pi * Q / 4).reshape((4,)*4)
    report(f"group-developed quadratic s={s}", U_group_developed(psi))

print("\n=== Family 4: permutation states (minimal support 256) ===")
for s in range(3):
    pi = random_bijection(s)
    report(f"permutation state pi s={s}", permutation_state_U(pi))

print("\n=== Family 5: P F4^{otimes4} (Bruzda-Helwig type, k=4) ===")
F = U_tensor_dft4()
for s in range(3):
    pi = random_bijection(100 + s)
    report(f"P F4^tensor4 random pi s={s}", U_PF(pi, F))
pi = random_bijection(0)
U = U_PF(pi, F)
psi2 = U @ F.conj().T
nz = int(np.sum(np.abs(psi2) > 1e-12))
err = np.max(np.abs(psi2[np.arange(256), pi] - 1/16))
print(f"LU check: support of (I x F^dag)|psi> = {nz} (expect 256); amplitude error {err:.2e}")

print("\n=== Family 6: two AME(4,4) blocks ===")
mul2 = [0, 2, 3, 1]
A4 = np.zeros((4,)*4, dtype=complex)
for x in range(4):
    for y in range(4):
        A4[x, y, x ^ y, x ^ mul2[y]] = 0.25
def product_blocks(P1, P2):
    sh1 = [4 if i in P1 else 1 for i in range(8)]
    sh2 = [4 if i in P2 else 1 for i in range(8)]
    assert sorted(P1 + P2) == list(range(8))
    B1 = A4.reshape(sh1)
    B2 = A4.reshape(sh2)
    return (B1 * B2).reshape((4,)*8)
for name, P1, P2 in [("blocks 0123|4567", [0,1,2,3], [4,5,6,7]),
                     ("interleaved", [0,2,4,6], [1,3,5,7]),
                     ("pairing (0,1,4,5)", [0,1,4,5], [2,3,6,7])]:
    T = product_blocks(P1, P2)
    report_state(f"AME44x2 {name}", T)

print("\n=== sanity: known 34/35 states ===")
sys.path.insert(0, r'D:\lefttosolve\oma-research')
try:
    import importlib.util
    spec = importlib.util.spec_from_file_location("af", r"D:\lefttosolve\oma-research\ame_fullopt.py")
    af = importlib.util.module_from_spec(spec); spec.loader.exec_module(af)
    Tj = af.build_jiyong()
    good, d = good_cuts_T(Tj)
    print(f"jiyong flat real state: good {len(good)}/35, maxdev {d.max():.3e}, sumdev {d.sum():.6f}")
    print("   failing cut:", CUTS[int(np.argmax(d))], flush=True)
except Exception as e:
    print("sanity failed:", e)

print(f"\ntime {time.time()-t0:.1f}s")
