import torch, numpy as np, time, sys
from itertools import combinations
torch.set_default_dtype(torch.float64)
subs=[]
for W in combinations(range(8),4):
    if tuple(sorted(set(range(8))-set(W))) not in subs: subs.append(W)
I=torch.eye(256,dtype=torch.complex128)/256
import ame_fullopt as A
T_NS=np.array(A.build_near(),dtype=np.complex128)  # (4,)*8
S=(0,1,2,3,4); Tc=(5,6,7)
perm=list(S)+list(Tc); inv=np.argsort(perm)
M_NS=T_NS.transpose(perm).reshape(1024,64)
print('M†M - I/64 max:',np.abs(M_NS.conj().T@M_NS-np.eye(64)/64).max(),flush=True)
# mixed cuts: 4-subsets W with 1<=|W∩T|<=3 (t=1,2,3); choose reps as in subs
mixed=[]
for W in subs:
    t=len(set(W)&set(Tc))
    if t in (1,2): mixed.append(W)
print('num mixed',len(mixed),flush=True)
M_NS_t=torch.tensor(M_NS,dtype=torch.complex128)
def make_T(M):
    return M.reshape((4,)*8).permute(*inv)
def loss_mixed(T):
    L=0.0; devs=[]
    for W in mixed:
        cc=[k for k in range(8) if k not in W]
        M=T.permute(*W,*cc).reshape(256,256); rho=M@M.conj().T
        d=((rho-I).abs()**2).sum(); L=L+d; devs.append(d)
    return L,torch.stack(devs)
def unpack(H):
    return H
def run(U0,iters,lr,tag):
    # U0 numpy 64x64 unitary; parameter A with U=exp(i(A+A^dag)); init A=(H0)/2 with H0=-i log U0
    from scipy.linalg import logm
    H0=-1j*logm(U0); H0=(H0+H0.conj().T)/2
    Apar=torch.tensor(H0/2,dtype=torch.complex128).requires_grad_(True)
    opt=torch.optim.Adam([Apar],lr=lr)
    best=1e9; t0=time.time()
    for it in range(iters):
        opt.zero_grad()
        H=Apar+Apar.conj().transpose(0,1)
        U=torch.linalg.matrix_exp(1j*H)
        M=M_NS_t@U.transpose(0,1)
        T=M.reshape((4,)*8).permute(*inv)
        L,d=loss_mixed(T)
        L.backward(); opt.step()
        v=float(L.detach())
        if v<best: best=v
        if it%100==0:
            print(f'[{tag}] it {it} L {v:.6f} ({v*256:.3f}/256) good {int((d.detach()<1e-9).sum())} best {best:.6f} t {time.time()-t0:.1f}s',flush=True)
    print(f'[{tag}] DONE best {best:.8f} ({best*256:.4f}/256)',flush=True)
    return best
if __name__=='__main__':
    # stationarity: gradient at U=I (A=0)
    Apar=torch.zeros(64,64,dtype=torch.complex128,requires_grad=True)
    H=Apar+Apar.conj().transpose(0,1); U=torch.linalg.matrix_exp(1j*H)
    M=M_NS_t@U.transpose(0,1)
    T=M.reshape((4,)*8).permute(*inv)
    L,d=loss_mixed(T); L.backward()
    print('stationarity: L',float(L),'grad norm',float(Apar.grad.norm()),'30 devs max',float(d.max()),'good',int((d.detach()<1e-9).sum()),flush=True)
    run(np.eye(64,dtype=complex),300,0.01,'UNS')
    rng=np.random.default_rng(0)
    for s in range(3):
        X=rng.normal(size=(64,64))+1j*rng.normal(size=(64,64))
        U0,_=np.linalg.qr(X)
        run(U0,300,0.01,f'haar{s}')
