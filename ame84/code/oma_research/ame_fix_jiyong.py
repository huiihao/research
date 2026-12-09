import torch, numpy as np, itertools, time, sys
from itertools import combinations
torch.set_default_dtype(torch.float64)
torch.manual_seed(0)
mul=[[0,0,0,0],[0,1,2,3],[0,2,3,1],[0,3,1,2]]
G=[[0,0,1,0,1,2,2,1],[0,0,2,2,1,1,1,0],[1,2,0,3,2,0,1,3],[0,2,3,0,1,0,3,1],
   [1,1,2,1,0,1,0,2],[2,1,0,0,1,0,3,1],[2,1,1,3,0,3,0,0],[1,0,3,1,2,1,0,0]]
def tr4(x): return 1 if x in (2,3) else 0
X=np.array(list(itertools.product(range(4),repeat=8)),dtype=np.int64)
psi=np.zeros(65536,dtype=complex)
for idx,x in enumerate(X):
    q=0
    for i in range(8):
        for j in range(i+1,8): q^=mul[G[i][j]][mul[x[i]][x[j]]]
    psi[idx]=(-1.0)**tr4(q)/256.0
x0=torch.tensor(psi.reshape((4,)*8))
subs=[]
for S in combinations(range(8),4):
    if tuple(sorted(set(range(8))-set(S))) not in subs: subs.append(S)
fail=(0,3,5,6); failT=tuple(sorted(fail)); compF=tuple(sorted(set(range(8))-set(fail)))
I=torch.eye(256,dtype=torch.complex128)
def loss_cuts(x,cuts):
    L=0.0
    for S in cuts:
        comp=[k for k in range(8) if k not in S]
        M=x.permute(*S,*comp).reshape(256,-1)
        rho=M@M.conj().T
        L=L+torch.linalg.matrix_norm(rho-I/256)**2
    return L
def apply_gate(x,U,i,j):
    perm=[i,j]+[k for k in range(8) if k not in (i,j)]
    inv=np.argsort(perm)
    y=x.permute(*perm).reshape(16,4096)
    y=U@y
    return y.reshape((4,)*8).permute(*inv)
pairs=[(i,j) for i in fail for j in compF]
# benchmark one pair
i,j=pairs[0]
sep=[S for S in subs if ((i in S)!=(j in S))]
print('pair',(i,j),'separated cuts',len(sep),'includes fail:',failT in [tuple(sorted(s)) for s in sep])
def run_pair(i,j,iters=200,lr=0.02,seed=0,noise=0.05):
    torch.manual_seed(seed)
    A=torch.randn(16,16,dtype=torch.complex128)*noise
    A.requires_grad_(True)
    opt=torch.optim.Adam([A],lr=lr)
    sep=[S for S in subs if ((i in S)!=(j in S))]
    best=1e9; bestH=None; t0=time.time()
    for it in range(iters):
        opt.zero_grad()
        Hh=A+A.conj().T
        U=torch.linalg.matrix_exp(1j*Hh)
        x=apply_gate(x0,U,i,j)
        L=loss_cuts(x,sep)
        L.backward(); opt.step()
        if float(L)<best: best=float(L); bestH=Hh.detach().clone()
        if it%50==0: print(f'  it {it} L {float(L):.8f} best {best:.8f} t {time.time()-t0:.1f}s',flush=True)
    return best,bestH,time.time()-t0
t0=time.time()
best,Hh,dt=run_pair(i,j,iters=60,seed=1)
print('BENCH best',best,'time',dt)
