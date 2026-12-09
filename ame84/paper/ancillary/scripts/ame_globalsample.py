import torch, numpy as np, time, sys
from itertools import combinations
torch.set_default_dtype(torch.float64)
subs=[]
for W in combinations(range(8),4):
    if tuple(sorted(set(range(8))-set(W))) not in subs: subs.append(W)
S5=(0,1,2,3,4); T3=(5,6,7)
mixed=[W for W in subs if len(set(W)&set(T3)) in (1,2)]
print('mixed cuts',len(mixed),flush=True)
I=torch.eye(256,dtype=torch.complex128)/256
X=np.array([[0,1],[1,0]],dtype=complex); Y=np.array([[0,-1j],[1j,0]]); Z=np.diag([1,-1]).astype(complex); Id=np.eye(2,dtype=complex)
def pauli_mat(x,z):
    R=np.array([[1]],dtype=complex)
    for k in range(10):
        xk=(x>>k)&1; zk=(z>>k)&1
        M=(1j*X@Z) if (xk and zk) else (X if xk else (Z if zk else Id))
        R=np.kron(R,M)
    return R
def build_P(vs):
    G=[pauli_mat(x,z) for (x,z) in vs]
    # check commutation
    for i in range(4):
        for j in range(i+1,4):
            if not np.allclose(G[i]@G[j],G[j]@G[i]): return None
    mats=[]
    for mask in range(16):
        M=np.eye(1024,dtype=complex)
        for b in range(4):
            if (mask>>b)&1: M=M@G[b]
        mats.append(M)
    P=sum(mats)/16.0
    return P
def make_W(P,seed=0):
    rng=np.random.default_rng(seed)
    Om=rng.normal(size=(1024,64))+1j*rng.normal(size=(1024,64))
    Q,_=np.linalg.qr(P@Om)
    return Q[:,:64]
def loss_mixed_T(T):
    L=0.0; d=[]
    for W in mixed:
        cc=[k for k in range(8) if k not in W]
        M=T.permute(*W,*cc).reshape(256,256); rho=M@M.conj().T
        dev=((rho-I).abs()**2).sum(); L=L+dev; d.append(dev)
    return L,torch.stack(d)
def opt_U(M_np,iters=150,lr=0.02,seed=0):
    torch.manual_seed(seed)
    H0=torch.randn(64,64,dtype=torch.complex128)
    H0=(H0+H0.conj().transpose(0,1))
    P=H0.clone().requires_grad_(True)
    opt=torch.optim.Adam([P],lr=lr)
    Mt=torch.tensor(M_np,dtype=torch.complex128)
    best=1e9
    for it in range(iters):
        opt.zero_grad()
        H=P+P.conj().transpose(0,1)
        U=torch.linalg.matrix_exp(1j*H)
        M=Mt@U.transpose(0,1)
        T=(M/8.0).reshape((4,)*8)
        L,d=loss_mixed_T(T)
        L.backward(); opt.step()
        v=float(L.detach()); best=min(best,v)
    return best
if __name__=='__main__':
    codes=[
     [(46,894),(581,827),(573,422),(903,47)],
     [(273,395),(622,91),(7,727),(507,681)],
     [(805,129),(696,1013),(509,618),(803,614)],
     [(414,210),(948,907),(795,709),(69,622)],
     [(41,625),(423,541),(1,988),(759,187)],
    ]
    for ci,vs in enumerate(codes):
        t0=time.time()
        P=build_P(vs)
        if P is None: print('code',ci,'noncommuting'); continue
        ev=np.linalg.eigvalsh(P); rank=int((ev>0.5).sum())
        # 4-uniformity check
        T=P.reshape((2,)*20); errs=[]
        for q in range(5):
            a=2*q; b=2*q+1
            U=np.trace(T,axis1=b,axis2=10+b)
            newpos={k:i for i,k in enumerate([k for k in range(10) if k!=b])}
            V=np.trace(U,axis1=newpos[a],axis2=9+newpos[a]).reshape(256,256)
            errs.append(np.abs(V-np.eye(256)/4).max())
        W=make_W(P,seed=ci)
        best=1e9
        for s in range(2):
            b=opt_U(W,iters=120,lr=0.02,seed=10*ci+s)
            best=min(best,b)
        print(f'code {ci} rank {rank} max4uniformerr {max(errs):.2e} bestU {best:.6f} ({best*256:.3f}/256) t {time.time()-t0:.1f}s',flush=True)
