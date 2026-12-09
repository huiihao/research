import numpy as np, sys, time
sys.path.insert(0, r'D:\lefttosolve\agents\mult_unitary')
from ame_lib import CUTS, CUT_INDEX
import torch
torch.set_default_dtype(torch.float64)

W = np.load(r'D:\lefttosolve\agents\mult_unitary\s53_WS.npy')      # 1024 x 64 (near-solution's V_S basis)
UNS = np.load(r'D:\lefttosolve\agents\mult_unitary\s53_UNS.npy')    # 64 x 64 ancilla basis
Wt = torch.tensor(W, dtype=torch.complex128)
I256 = torch.eye(256, dtype=torch.complex128)/256.0
FAIL = tuple(sorted((0,2,3,5))); fi = CUT_INDEX[FAIL]

from scipy.linalg import logm
H_NS = -1j*logm(UNS); H_NS = (H_NS + H_NS.conj().T)/2
H0 = torch.tensor(H_NS, dtype=torch.complex128)
print("check expm(i H_NS) ~ U_NS:", np.linalg.norm(np.array(torch.linalg.matrix_exp(1j*H0)) - UNS), flush=True)

m = int(sys.argv[1]) if len(sys.argv)>1 else 32
eps = 1e-3
rng = np.random.default_rng(0)
# random Hermitian orthonormal directions D_i (Tr D_i^2 = 1)
Ds = []
for _ in range(m):
    A = rng.normal(size=(64,64)) + 1j*rng.normal(size=(64,64))
    D = (A + A.conj().T)/2
    D = D / np.sqrt(np.real(np.trace(D.conj().T @ D)))
    Ds.append(torch.tensor(D, dtype=torch.complex128))
Dt = torch.stack(Ds)   # m x 64 x 64
Dr = Dt.real.clone(); Di = Dt.imag.clone()
def build_H(tvec, offset=None):
    H = H0 + torch.einsum('k,kij->ij', tvec, Dr) + 1j*torch.einsum('k,kij->ij', tvec, Di)
    if offset is not None:
        H = H + offset
    return H

def loss_of_H(H):
    U = torch.linalg.matrix_exp(1j*H)
    T = (Wt @ U / 8.0).reshape((4,)*8)
    L = 0.0; devs=[]
    for S in CUTS:
        cc=[k for k in range(8) if k not in S]
        M=T.permute(*S,*cc).reshape(256,256)
        R=M@M.conj().transpose(0,1)-I256
        d=(R.abs()**2).sum(); L=L+d; devs.append(d)
    return L, devs

def grad_at(tvec):
    H = build_H(tvec)
    L, _ = loss_of_H(H)
    g, = torch.autograd.grad(L, tvec)
    return g

t0=time.time()
# baseline gradient and loss at t=0
tvec = torch.zeros(m, dtype=torch.float64, requires_grad=True)
H = build_H(tvec)
L0, devs0 = loss_of_H(H)
g0 = torch.autograd.grad(L0, tvec)[0]
print(f"at V_S/U_NS: loss {float(L0):.8f} ({float(L0)*256:.4f}/256)  ||proj grad|| {float(g0.norm()):.3e}  failcut {float(devs0[fi]):.6f}", flush=True)

Hess = np.zeros((m,m))
for j in range(m):
    for sgn in (+1,-1):
        tv = torch.zeros(m, dtype=torch.float64, requires_grad=True)
        with torch.no_grad():
            pass
        Hj = build_H(tv, offset=sgn*eps*Dt[j])
        Lj, _ = loss_of_H(Hj)
        gj = torch.autograd.grad(Lj, tv)[0]
        if sgn==+1: gp = gj.detach().numpy().copy()
        else: gm = gj.detach().numpy().copy()
    Hess[:,j] = (gp - gm)/(2*eps)
    if j%8==0:
        print(f"  direction {j}/{m} done ({time.time()-t0:.1f}s)", flush=True)
Hess = (Hess + Hess.T)/2
ev = np.linalg.eigvalsh(Hess)
print("\nsampled Hessian eigenvalues (U-slice at fixed V_S, m=%d):"%m, flush=True)
print("  smallest:", np.round(ev[:10], 6), flush=True)
print("  largest: ", np.round(ev[-5:], 6), flush=True)
print("  number negative:", int((ev < -1e-8).sum()), " min eigenvalue:", ev.min(), flush=True)
np.save(r'D:\lefttosolve\agents\mult_unitary\hess_U_slice.npy', Hess)
print(f"time {time.time()-t0:.1f}s", flush=True)
