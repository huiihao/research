import numpy as np, sys, time
sys.path.insert(0, r'D:\lefttosolve\agents\mult_unitary')
from ame_lib import devs_T, CUTS
B = np.load(r'D:\lefttosolve\agents\mult_unitary\s53_B.npy')   # 1024 x 64 orthonormal basis of V

def make_state(Uanc):
    return (B @ Uanc / 8.0).reshape((4,) * 8)
def score(T):
    d = devs_T(np.asarray(T))
    return int((d < 1e-10).sum()), float(d.sum()), float(d.max())

def dft(n):
    w = np.exp(2j * np.pi / n)
    x = np.arange(n)
    return (w ** (x[:, None] * x[None, :])) / np.sqrt(n)

def ququart_hadamard():
    return np.array([[1j ** (a * b) for b in range(4)] for a in range(4)]) / 2.0

print("--- structured purifications ---", flush=True)
Uopts = {
    "I": np.eye(64, dtype=complex),
    "F64 (DFT)": dft(64),
    "H4^x3 (local)": np.kron(np.kron(ququart_hadamard(), ququart_hadamard()), ququart_hadamard()),
}
# permutation matrices from a few 3-ququart bijections
for seed in range(3):
    r = np.random.default_rng(seed)
    p = r.permutation(64)
    P = np.zeros((64,64), dtype=complex); P[np.arange(64), p] = 1
    Uopts[f"random permutation {seed}"] = P
# logical Fourier on the codespace: F applied inside V (nonlocal in ancilla)
Uopts["F64 via B (logical)"] = None  # placeholder

best = (-1, 1e9, None)
for nm, U in Uopts.items():
    if U is None:
        continue
    T = make_state(U)
    g, s, m = score(T)
    print(f"{nm:28s} good {g:2d}/35 sumdev {s:.5f} maxdev {m:.4f}", flush=True)
    if (g, -s) > (best[0], -best[1]):
        best = (g, s, U.copy())

# short Riemannian optimization over U(64): U = expm(i H), H Hermitian
try:
    import torch
    torch.set_default_dtype(torch.float64)
    Bt = torch.tensor(B, dtype=torch.complex128)
    I = torch.eye(256, dtype=torch.complex128) / 256
    def loss_and_good(H):
        U = torch.linalg.matrix_exp(1j * (H + H.conj().transpose(0,1)))
        T = (Bt @ U / 8.0).reshape((4,)*8)
        L = 0.0; devs = []
        for S in CUTS:
            comp = [k for k in range(8) if k not in S]
            M = T.permute(*S, *comp).reshape(256, 256)
            R = M @ M.conj().transpose(0,1) - I
            L = L + (R.abs()**2).sum()
            devs.append(float((R.abs()**2).sum().detach()))
        return L, devs
    torch.manual_seed(0)
    H = torch.zeros(64,64, dtype=torch.complex128, requires_grad=True)
    opt = torch.optim.Adam([H], lr=0.02)
    t0 = time.time()
    bestg = (0, 1e9)
    for it in range(120):
        opt.zero_grad()
        if it == 60:
            for gpar in opt.param_groups: gpar['lr'] = 0.005
        L, devs = loss_and_good(H)
        L.backward(); opt.step()
        if it % 20 == 0:
            with torch.no_grad():
                L2, devs2 = loss_and_good(H)
                g = sum(1 for x in devs2 if x < 1e-10)
                print(f"opt it {it:3d} good {g:2d}/35 sumdev {float(L2):.5f} ({time.time()-t0:.1f}s)", flush=True)
                if (g, 1e9) > (bestg[0], 1e9-bestg[1]):
                    bestg = (g, float(L2))
    with torch.no_grad():
        L2, devs2 = loss_and_good(H)
        g = sum(1 for x in devs2 if x < 1e-10)
    print(f"optimization final: good {g}/35 sumdev {float(L2):.5f}", flush=True)
except ImportError:
    print("torch unavailable")
print("done")
