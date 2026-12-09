import numpy as np, time, itertools, sys, os
sys.path.insert(0, r'D:\lefttosolve\agents\mult_unitary')
from ame_lib import *
import ame_lib as L

rng = np.random.default_rng(12345)
X = digits()   # 256 x 4 digits, X[n] = base-4 digits of n

def state_dot(a, b):
    """psi(x,y) = i^{a(x) . b(y)} / 256, dot product in Z_4^4; a,b permutations of [256]."""
    A = X[a]           # (256,4) digits of a(x)
    B = X[b]           # (256,4) digits of b(y)
    E = (A @ B.T) % 4  # (256,256) exponent mod 4
    return np.exp(0.5j * np.pi * E) / 256.0

def state_intprod(a, b):
    """psi(x,y) = omega^{a(x)*b(y)}/256, omega = exp(2 pi i/256), integer product mod 256."""
    E = (a[:, None] * b[None, :]) % 256
    return np.exp(2j * np.pi * E / 256.0) / 256.0

def ev(T):
    d = devs_T(np.asarray(T).reshape((4,)*8))
    return int((d < 1e-10).sum()), float(d.sum()), float(d.max())

def digit_affine(seed):
    """Random permutation x -> (u_i * x_i + v_i) mod 4 per base-4 digit, optionally permuting digits."""
    r = np.random.default_rng(seed)
    u = r.choice([1, 3], 4)
    v = r.integers(0, 4, 4)
    perm = r.permutation(4)
    def f(n):
        ds = X[n].copy()
        ds = (u * ds + v) % 4
        ds = ds[perm]
        return ds[0] + 4*ds[1] + 16*ds[2] + 64*ds[3]
    return np.array([f(n) for n in range(256)])

def affine_mod256(seed):
    """Random affine x -> u x + v mod 256, u odd."""
    r = np.random.default_rng(seed)
    u = int(r.choice([u for u in range(256) if u % 2 == 1]))
    v = int(r.integers(0, 256))
    return (u * np.arange(256) + v) % 256

def bit_affine(seed, nbits=8):
    """Random affine map over F_2^8, as a permutation of 0..255."""
    r = np.random.default_rng(seed)
    while True:
        A = r.integers(0, 2, (nbits, nbits))
        if abs(round(np.linalg.det(A.astype(float)))) % 2 == 1:
            break
    At = A.T
    vals = np.arange(256)
    bits = ((vals[:, None] >> np.arange(nbits)[None, :]) & 1)   # (256,8)
    out = (bits @ At + r.integers(0, 2, nbits)) % 2
    return (out * (1 << np.arange(nbits))[None, :]).sum(1)

t0 = time.time()
print("=== dot-product family psi = i^{a(x).b(y)}/256 over Z_4^4 ===", flush=True)
# baselines
idp = np.arange(256)
for nm, a, b in [("a=b=id", idp, idp),
                 ("a=digit-affine,b=id", digit_affine(0), idp),
                 ("a=id,b=digit-affine", idp, digit_affine(1))]:
    g, s, m = ev(state_dot(a, b))
    print(f"{nm:35s} good {g:2d} sumdev {s:.4f} maxdev {m:.4f}", flush=True)

best = (1e9, None, None, None)
res = []
for trial in range(60):
    kind = trial % 3
    if kind == 0:
        a = rng.permutation(256); b = digit_affine(1000 + trial)
    elif kind == 1:
        a = digit_affine(2000 + trial); b = rng.permutation(256)
    else:
        a = rng.permutation(256); b = rng.permutation(256)
    g, s, m = ev(state_dot(a, b))
    res.append((g, s))
    if s < best[0]:
        best = (s, g, a.copy(), b.copy())
        print(f"trial {trial:3d} kind {kind} good {g:2d} sumdev {s:.4f} NEW BEST", flush=True)
print(f"dot-product random scan: best sumdev {best[0]:.5f}, good {best[1]}; good distribution:",
      {k: sum(1 for x in res if x[0] == k) for k in sorted(set(x[0] for x in res))}, flush=True)

# hill climb on the best random point (transpositions of a or b)
sa, ga, A, B = best
a, b = A.copy(), B.copy()
cur_g, cur_s, _ = ev(state_dot(a, b))
print(f"hill climb start good {cur_g} sumdev {cur_s:.5f}", flush=True)
for step in range(300):
    which = rng.integers(0, 2)
    i, j = rng.integers(0, 256, 2)
    if i == j:
        continue
    if which == 0:
        a[i], a[j] = a[j], a[i]
    else:
        b[i], b[j] = b[j], b[i]
    g, s, m = ev(state_dot(a, b))
    if s < cur_s - 1e-12:
        cur_g, cur_s = g, s
        if step < 50 or step % 25 == 0:
            print(f"  step {step:3d} good {g:2d} sumdev {s:.5f}", flush=True)
    else:
        if which == 0:
            a[i], a[j] = a[j], a[i]
        else:
            b[i], b[j] = b[j], b[i]
print(f"dot-product hill climb final good {cur_g} sumdev {cur_s:.5f}  ({time.time()-t0:.0f}s)", flush=True)

print("\n=== integer-product family psi = omega^{a(x)b(y)}/256 (monomial orbit of F256) ===", flush=True)
for nm, a, b in [("a=b=id (DFT256)", idp, idp),
                 ("a=digit-affine,b=id", digit_affine(3), idp),
                 ("a=id,b=affine256", idp, affine_mod256(4))]:
    g, s, m = ev(state_intprod(a, b))
    print(f"{nm:35s} good {g:2d} sumdev {s:.4f} maxdev {m:.4f}", flush=True)
best2 = (1e9, None, None, None); res2 = []
for trial in range(40):
    kind = trial % 4
    if kind == 0:
        a = rng.permutation(256); b = affine_mod256(3000 + trial)
    elif kind == 1:
        a = affine_mod256(4000 + trial); b = rng.permutation(256)
    elif kind == 2:
        a = bit_affine(5000 + trial); b = rng.permutation(256)
    else:
        a = rng.permutation(256); b = bit_affine(6000 + trial)
    g, s, m = ev(state_intprod(a, b))
    res2.append((g, s))
    if s < best2[0]:
        best2 = (s, g, a.copy(), b.copy())
        print(f"trial {trial:3d} kind {kind} good {g:2d} sumdev {s:.4f} NEW BEST", flush=True)
print(f"int-product random scan: best sumdev {best2[0]:.5f}, good {best2[1]}; good distribution:",
      {k: sum(1 for x in res2 if x[0] == k) for k in sorted(set(x[0] for x in res2))}, flush=True)
print(f"total time {time.time()-t0:.0f}s")
