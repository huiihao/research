import numpy as np, itertools, sys, time
sys.path.insert(0, r'D:\lefttosolve\agents\mult_unitary')
from families import F, sylvester, dita8
import torch
torch.set_default_dtype(torch.float64)

m=4; n=16
patterns=[T for T in itertools.combinations(range(2*m), m)]
# precompute index arrays for each pattern
idx=np.arange(n*n)
rows=np.array([(idx//n)>>i & 1 for i in range(m)])   # m x 256
cols=np.array([(idx%n)>>i & 1 for i in range(m)])
full=np.vstack([rows,cols])   # 8 x 256 (bit 0..3 row bits, 4..7 col bits)
PAT=[]
for T in patterns:
    Tc=[b for b in range(2*m) if b not in T]
    it=sum(full[b]<<k for k,b in enumerate(T))
    ic=sum(full[b]<<k for k,b in enumerate(Tc))
    PAT.append((it.astype(np.int64), ic.astype(np.int64)))

def resh_all(U):
    # U: torch complex 16x16; returns list of 16x16 reshufflings
    out=[]
    for (it,ic) in PAT:
        M=torch.zeros(256, dtype=torch.complex128)
        M[torch.tensor(it)] = U.reshape(-1)
        # careful: M indexed by it (row) and ic (col); build 16x16
        M2=torch.zeros((16,16), dtype=torch.complex128)
        M2[torch.tensor(it), torch.tensor(ic)] = U.reshape(-1)
        out.append(M2)
    return out

def loss_and_good(A_np):
    A=torch.tensor(A_np,dtype=torch.complex128)
    L=0.0; good=0
    I=torch.eye(16,dtype=torch.complex128)
    for M in resh_all(A):
        R=M@M.conj().transpose(0,1)-16*I
        L=L+(R.abs()**2).sum()
        if float((R.abs()**2).sum())<1e-16: good+=1
    return float(L), good

# quick check: bare bases
for nm,A in [("F16",F(16)),("Sylvester16",sylvester(16)),("F4xF4",np.kron(F(4),F(4))),
             ("H4xH4",np.kron(sylvester(4),sylvester(4)))]:
    L,g=loss_and_good(A)
    print(f"{nm:14s} good patterns {g//2}/35 (unordered)  pattern-loss {L:.4f}", flush=True)

# phase-orbit optimization of a base order-16 Hadamard
def optimize(base, steps=400, lr=0.03, seed=0):
    torch.manual_seed(seed)
    alpha=torch.zeros(16,dtype=torch.float64,requires_grad=True)
    beta=torch.zeros(16,dtype=torch.float64,requires_grad=True)
    B=torch.tensor(base,dtype=torch.complex128)
    opt=torch.optim.Adam([alpha,beta],lr=lr)
    I=torch.eye(16,dtype=torch.complex128)
    best=(0,1e9)
    for it in range(steps):
        opt.zero_grad()
        D1=torch.diag(torch.exp(1j*alpha)); D2=torch.diag(torch.exp(1j*beta))
        A=D1@B@D2
        L=0.0
        for M in resh_all(A):
            R=M@M.conj().transpose(0,1)-16*I
            L=L+(R.abs()**2).sum()
        L.backward(); opt.step()
        if it%100==0:
            with torch.no_grad():
                A=D1@B@D2
                g=0
                for M in resh_all(A):
                    R=M@M.conj().transpose(0,1)-16*I
                    if float((R.abs()**2).sum())<1e-16: g+=1
                print(f"  [{it}] loss {float(L):.5f} good {g//2}/35", flush=True)
    with torch.no_grad():
        A=(torch.diag(torch.exp(1j*alpha))@B@torch.diag(torch.exp(1j*beta)))
        g=0
        for M in resh_all(A):
            R=M@M.conj().transpose(0,1)-16*I
            if float((R.abs()**2).sum())<1e-16: g+=1
    print(f"  FINAL good {g//2}/35  loss {float(L):.5f}", flush=True)
    return A.detach().numpy()

t0=time.time()
print("\nphase-orbit optimization of order-16 Hadamards (bound for the [16,16] tensor product):", flush=True)
for nm,base in [("Sylvester16",sylvester(16)),("F16",F(16))]:
    print(" base",nm, flush=True)
    A=optimize(base, steps=300, lr=0.03, seed=0)
    np.save(r'D:\lefttosolve\agents\mult_unitary\param_families\best_order16_%s.npy'%nm, A)
print(f"time {time.time()-t0:.1f}s", flush=True)
