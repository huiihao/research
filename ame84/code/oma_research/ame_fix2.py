import torch, numpy as np, itertools, time, sys
from itertools import combinations
torch.set_default_dtype(torch.float64)
mul=[[0,0,0,0],[0,1,2,3],[0,2,3,1],[0,3,1,2]]
G=[[0,0,1,0,1,2,2,1],[0,0,2,2,1,1,1,0],[1,2,0,3,2,0,1,3],[0,2,3,0,1,0,3,1],
   [1,1,2,1,0,1,0,2],[2,1,0,0,1,0,3,1],[2,1,1,3,0,3,0,0],[1,0,3,1,2,1,0,0]]
def tr4(x): return 1 if x in (2,3) else 0
X=np.array(list(itertools.product(range(4),repeat=8)),dtype=np.int64)
psi=np.zeros(65536,dtype=np.float32).astype(np.complex64)
for idx,x in enumerate(X):
    q=0
    for i in range(8):
        for j in range(i+1,8): q^=mul[G[i][j]][mul[x[i]][x[j]]]
    psi[idx]=((-1.0)**tr4(q))/256.0
x0=torch.tensor(psi.reshape((4,)*8),dtype=torch.complex64)
subs=[]
for S in combinations(range(8),4):
    if tuple(sorted(set(range(8))-set(S))) not in subs: subs.append(S)
fail=(0,3,5,6); failT=tuple(sorted(fail)); compF=tuple(sorted(set(range(8))-set(fail)))
I4=torch.eye(256,dtype=torch.complex64)/256
def mats(x,cuts):
    return torch.stack([x.permute(*S,*[k for k in range(8) if k not in S]).reshape(256,256) for S in cuts])
def devs(x,cuts):
    M=mats(x,cuts)
    rho=torch.bmm(M,M.conj().transpose(1,2))
    d=rho-I4
    return (d.abs()**2).sum(dim=(1,2))
def apply_gate(x,U,i,j):
    perm=[i,j]+[k for k in range(8) if k not in (i,j)]
    inv=np.argsort(perm)
    y=x.permute(*perm).reshape(16,4096)
    y=U@y
    return y.reshape((4,)*8).permute(*inv)
def run(i,j,iters,seed,lr=0.02,noise=0.03):
    torch.manual_seed(seed)
    A=(torch.randn(16,16,dtype=torch.complex64)*noise).requires_grad_(True)
    opt=torch.optim.Adam([A],lr=lr)
    sep=[S for S in subs if ((i in S)!=(j in S))]
    good=[S for S in sep if tuple(sorted(S))!=failT and tuple(sorted(set(range(8))-set(S)))!=failT]
    failc=[S for S in sep if tuple(sorted(S))==failT or tuple(sorted(set(range(8))-set(S)))==failT]
    best=1e9; t0=time.time(); traj=[]
    for it in range(iters):
        opt.zero_grad()
        U=torch.linalg.matrix_exp(1j*(A+A.conj().T))
        x=apply_gate(x0,U,i,j)
        dg=devs(x,good); df=devs(x,failc)
        L=dg.sum()+df.sum()
        L.backward(); opt.step()
        v=float(L.detach()); traj.append((it,v,float(dg.sum().detach()),float(df.sum().detach())))
        if v<best: best=v
        if it%50==0: print(f'  it {it:4d} L {v:.8f} good {float(dg.sum()):.8f} fail {float(df.sum()):.8f} t {time.time()-t0:.1f}s',flush=True)
    return best,traj,U.detach()
if __name__=='__main__':
    i,j=0,1
    for seed in (1,2):
        print('seed',seed)
        best,traj,U=run(i,j,400,seed)
        print('RESULT pair',(i,j),'seed',seed,'best',best)
        print(' last:',traj[-1])
