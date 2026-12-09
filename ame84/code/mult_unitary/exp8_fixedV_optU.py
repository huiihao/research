import numpy as np, sys, time, importlib.util
sys.path.insert(0, r'D:\lefttosolve\agents\mult_unitary')
from ame_lib import devs_T, CUTS, CUT_INDEX
import torch
torch.set_default_dtype(torch.float64)

spec = importlib.util.spec_from_file_location("af", r"D:\lefttosolve\oma-research\ame_fullopt.py")
af = importlib.util.module_from_spec(spec); spec.loader.exec_module(af)
Tn = af.build_near().reshape((4,)*8)          # team's 34/35 state (rank-64 failing cut)
S = (0,1,2,3,4); comp = (5,6,7)
Psi = Tn.transpose(S+comp).reshape(1024,64)
U_svd, s, Vh = np.linalg.svd(Psi, full_matrices=False)
print("5|3 Schmidt values: min", s.min(), "max", s.max(), "rank", int((s>1e-9).sum()), flush=True)
print("expected 1/8 =", 1/8, flush=True)
W = U_svd[:, :64]              # 1024 x 64 isometry (basis of V_S)
U_NS = Vh                      # |psi> = (W U_NS)/8 = Psi
# check reproduction
Psi_rec = W @ U_NS / 8.0
print("reproduction error ||Psi - W U_NS/8|| =", np.linalg.norm(Psi - Psi_rec), flush=True)

def state_t(U):
    return (W @ U / 8.0).reshape((4,)*8)
def devs(U):
    return devs_T(state_t(U))
def good_count(d):
    return int((d < 1e-10).sum())

FAIL = tuple(sorted((0,2,3,5)))
fi = CUT_INDEX[FAIL]
print("failing cut index", fi, CUTS[fi], flush=True)

U0 = U_NS
d0 = devs(U0)
print(f"U=U_NS (near-solution gauge): good {good_count(d0)}/35 sumdev {d0.sum():.6f} failcut dev {d0[fi]:.6f} (= {d0[fi]*256:.4f}/256)", flush=True)
# what does the failing cut's type look like w.r.t. S?
print("failing cut parties:", CUTS[fi], "V-parties:", [p for p in CUTS[fi] if p in S], "A-parties:", [p for p in CUTS[fi] if p not in S], flush=True)

# U = I and random U: is U gauge?
rng = np.random.default_rng(0)
for nm, U in [("I", np.eye(64,dtype=complex))]:
    d = devs(U); print(f"U={nm}: good {good_count(d)}/35 sumdev {d.sum():.6f} failcut dev {d[fi]:.6f} (= {d[fi]*256:.4f}/256)", flush=True)
for seed in range(3):
    r = np.random.default_rng(seed)
    R = r.normal(size=(64,64))+1j*r.normal(size=(64,64)); Q,_ = np.linalg.qr(R)
    d = devs(Q); print(f"U=random{seed}: good {good_count(d)}/35 sumdev {d.sum():.6f} failcut dev {d[fi]:.6f} (= {d[fi]*256:.4f}/256)", flush=True)
# gauge test: compare deviation vectors for U_NS vs U=I on the 30 mixed cuts
dI = devs(np.eye(64,dtype=complex))
mixed = [i for i in range(35) if (sum(1 for p in CUTS[i] if p in S) in (2,3))]
print("number of mixed cuts (2V/3V):", len(mixed), flush=True)
print("max |dev(U_NS)-dev(I)| over mixed cuts:", float(np.max(np.abs(d0[mixed]-dI[mixed]))), flush=True)
print("=> U is gauge?", bool(np.max(np.abs(d0[mixed]-dI[mixed]))<1e-9), flush=True)

# ---------------- optimize U with V_S fixed ----------------
Wt = torch.tensor(W, dtype=torch.complex128)
I256 = torch.eye(256, dtype=torch.complex128)/256.0
def loss_devs(H):
    U = torch.linalg.matrix_exp(1j*(H+H.conj().transpose(0,1)))
    T = (Wt @ U / 8.0).reshape((4,)*8)
    L = 0.0; devs_list=[]
    for Si in CUTS:
        cc=[k for k in range(8) if k not in Si]
        M=T.permute(*Si,*cc).reshape(256,256)
        R=M@M.conj().transpose(0,1)-I256
        dd=(R.abs()**2).sum(); L=L+dd; devs_list.append(float(dd.detach()))
    return L, devs_list

def optimize(start_kind, steps=150, lr=0.01, seed=0):
    torch.manual_seed(seed)
    if start_kind == 'NS':
        # initialize at U_NS: H with expm(i(H+H^dag)) = U_NS via logm
        from scipy.linalg import logm
        Hmat = -1j*logm(U_NS)
        Hmat = (Hmat+Hmat.conj().T)/2
        H0 = torch.tensor(Hmat/2.0, dtype=torch.complex128)   # U = expm(i(H+H^dag)), H=A/2 gives U_NS
    else:
        H0 = torch.randn(64,64,dtype=torch.complex128)*0.1
    H = H0.clone().requires_grad_(True)
    opt = torch.optim.Adam([H], lr=lr)
    best = (0, 1e9, None)
    for it in range(steps):
        opt.zero_grad()
        L, devs_list = loss_devs(H)
        L.backward(); opt.step()
        if it % 30 == 0:
            with torch.no_grad():
                L2, dl = loss_devs(H)
                g = sum(1 for x in dl if x<1e-10)
                print(f"  [{start_kind}] it {it:3d} good {g:2d}/35 sumdev {float(L2):.6f} failcut {dl[fi]:.6f} (= {dl[fi]*256:.4f}/256)", flush=True)
        # track best in terms of (good, -sumdev)
        with torch.no_grad():
            Lc = float(L.detach())
            if Lc < best[1]:
                best = (sum(1 for x in devs_list if x<1e-10), Lc, H.detach().clone())
    with torch.no_grad():
        L2, dl = loss_devs(H)
    print(f"  [{start_kind}] FINAL good {sum(1 for x in dl if x<1e-10)}/35 sumdev {float(L2):.6f} failcut {dl[fi]:.6f} (= {dl[fi]*256:.4f}/256)", flush=True)
    return H.detach(), float(L2), dl

print("\n--- fixed V_S, optimize ancilla U ---", flush=True)
# gradient at U_NS
Hns = None
from scipy.linalg import logm
Hmat = -1j*logm(U_NS); Hmat = (Hmat+Hmat.conj().T)/2
Hns = torch.tensor(Hmat/2.0, dtype=torch.complex128).requires_grad_(True)
L, dl = loss_devs(Hns); L.backward()
print("gradient norm at U_NS:", float(Hns.grad.norm()), " loss:", float(L), flush=True)
Hns = Hns.detach()

t0=time.time()
Hns2, L2, dl2 = optimize('NS', steps=120, lr=0.01, seed=0)
print("time", time.time()-t0, flush=True)
Hr, Lr, dlr = optimize('random', steps=120, lr=0.01, seed=1)
print("time", time.time()-t0, flush=True)
np.save(r'D:\lefttosolve\agents\mult_unitary\s53_WS.npy', W)
np.save(r'D:\lefttosolve\agents\mult_unitary\s53_UNS.npy', U_NS)
