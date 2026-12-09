import numpy as np, time, sys
sys.path.insert(0, r'D:\lefttosolve\agents\mult_unitary')
from ame_lib import *

t0 = time.time()

def rep(name, T, ranks=False):
    T = np.asarray(T).reshape((4,)*8)
    good, d = good_cuts_T(T)
    rs = ""
    if ranks:
        rr = all_ranks(T)
        rs = f" rankset {sorted(set(rr.tolist()))}"
    print(f"{name:46s} good {len(good):2d}/35 maxdev {d.max():.4f} sumdev {d.sum():.4f}{rs}", flush=True)
    return good, d

print("=== DFT_m states: T = exp(2 pi i x y / m)/256, x,y in Z_256, base-4 parties ===")
dft_good = {}
for m in [2, 4, 8, 16, 32, 64, 128, 256]:
    g, d = rep(f"DFT_m m={m}", state_dft(m))
    dft_good[m] = g
print("  m=256 good cuts:", dft_good[256])
print("  DFT256 rank pattern:", [(CUTS[i], int(r)) for i, r in enumerate(all_ranks(state_dft(256)))])
print("  DFT256 good cuts:", dft_good[256])

print("\n=== Tensor DFT4 (product of 4 Bell pairs) ===")
T4 = state_tensor_dft4()
g, d = rep("F4^{otimes 4}", T4)
print("  good cuts:", g)

print("\n=== bicharacter flat states over Z_4^4, C invertible mod 4 ===")
X = digits()
for Cname, C in [("I", np.eye(4, dtype=int)),
                 ("all-ones", np.ones((4,4), dtype=int)),
                 ("swap01+swap23", np.array([[0,1,0,0],[1,0,0,0],[0,0,0,1],[0,0,1,0]])),
                 ("H2-like", np.array([[1,1,0,0],[1,-1,0,0],[0,0,1,1],[0,0,1,-1]]))]:
    T = state_bichar(C, 4)
    g, d = rep(f"bichar C={Cname}", T)
    print("     good:", g)
rng = np.random.default_rng(11)
for s in range(3):
    C = rng.integers(0, 4, (4,4))
    g, d = rep(f"bichar random C s={s}", state_bichar(C, 4))
    print("     good:", g)

print("\n=== group-developed states, psi = a Z4 phase function on Z_4^4 ===")
# linear character -> tensor DFT
psi_lin = np.zeros((4,4,4,4), dtype=np.int64)
for a in range(256):
    d = X[a]
    psi_lin[d[0], d[1], d[2], d[3]] = (d[0] + 2*d[1]) % 4
g, d = rep("group-developed linear phase (1,2,0,0)", state_group_developed(psi_lin))
# quadratic bent-like: f(d) = sum d_i^2 mod 4
psi_q = np.zeros((4,4,4,4), dtype=np.int64)
for a in range(256):
    d = X[a]
    psi_q[d[0], d[1], d[2], d[3]] = int((d[0]**2 + d[1]**2 + d[2]**2 + d[3]**2) % 4)
g, d = rep("group-developed quadratic sum d_i^2", state_group_developed(psi_q))
# random phases are not unitary at row|col cut, included for contrast
psi_r = rng.integers(0, 4, (4,4,4,4))
g, d = rep("group-developed random phases (not Hadamard)", state_group_developed(psi_r))

print("\n=== minimal-support states (Bernal-excluded class) ===")
for s in range(2):
    pi = random_bijection(s)
    T = state_permutation(pi)
    g, d = rep(f"permutation state pi s={s}", T)
    print("     good:", g)
# diagonal state with random unimodular coefficients
dvec = np.exp(2j*np.pi*rng.integers(0, 4, 256)/4)
T = state_diagonal(dvec)
g, d = rep("diagonal state random phases", T)
print("     good:", g, " ranks:", sorted(set(all_ranks(T).tolist())))

print("\n=== Bruzda-Helwig ansatz P F4^{otimes 4} (k=4) ===")
for s in range(3):
    pi = random_bijection(100 + s)
    T = state_PF4(pi)
    g, d = rep(f"P F4^t4 pi s={s}", T)
    print("     good:", g)
# LU check: (I x Fdag) T should be a permutation state (support 256)
F = np.array([[1j ** (a * b) for b in range(4)] for a in range(4)]) / 2.0
F4t = np.kron(np.kron(F, F), np.kron(F, F))     # entries 1/16, unitary
T = state_PF4(np.random.default_rng(0).permutation(256))
Tmat = T.reshape(256, 256)
# T = (P F4t)/16 ; apply (I x F4t^dag) on the Y side, then multiply by 16 to compare with P
Tp = (Tmat @ F4t.conj().T) * 16.0
nz = int((np.abs(Tp) > 1e-9).sum())
print(f"  support of 16*(I x F4t^dag)|psi> = {nz} (expect 256); max |off-support| = {np.abs(Tp).min():.2e}")

print("\n=== product of two AME(4,4) states (18/35) ===")
for name, P1, P2 in [("0123|4567", [0,1,2,3], [4,5,6,7]),
                     ("interleaved 0246|1357", [0,2,4,6], [1,3,5,7]),
                     ("0145|2367", [0,1,4,5], [2,3,6,7])]:
    T = state_product_blocks(P1, P2)
    g, d = rep(f"AME44x2 {name}", T)
    print("     good:", g)

print("\n=== known near-AME states ===")
import importlib.util
spec = importlib.util.spec_from_file_location("af", r"D:\lefttosolve\oma-research\ame_fullopt.py")
af = importlib.util.module_from_spec(spec); spec.loader.exec_module(af)
Tj = af.build_jiyong()
g, d = rep("jiyong GF(4) graph state", Tj)
print("     failing cut:", CUTS[int(np.argmax(d))], "dev*256 =", d.max()*256)
Tn = af.build_near()
g, d = rep("two-block gated near-solution", Tn)
print("     failing cut:", CUTS[int(np.argmax(d))], "dev*256 =", d.max()*256)

print(f"\ntotal time {time.time()-t0:.1f}s")
