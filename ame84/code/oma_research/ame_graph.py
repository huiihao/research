import numpy as np, torch, itertools
from itertools import combinations
torch.set_default_dtype(torch.float64)
n=8; d=4
X=torch.tensor(list(itertools.product(range(d), repeat=n)),dtype=torch.long)  # (65536,8)
subsets=[]
for S in combinations(range(n),n//2):
    if tuple(sorted(set(range(n))-set(S))) not in subsets: subsets.append(S)
I=torch.eye(d**(n//2),dtype=torch.complex128)/d**(n//2)

def state(H,edges):
    vals=torch.ones(X.shape[0],dtype=torch.complex128)
    for (i,j) in edges:
        vals=vals*H[X[:,i],X[:,j]]
    nrm=torch.linalg.norm(vals)
    return vals/nrm

def loss_of(H,edges):
    s=state(H,edges).reshape((d,)*n); loss=0.0
    for S in subsets:
        comp=[i for i in range(n) if i not in S]
        T2=s.permute(list(S)+comp).reshape(d**(n//2),-1)
        rho=T2@T2.conj().transpose(0,1)
        loss=loss+torch.sum(torch.abs(rho-I)**2)
    return loss

graphs={
 'K8':[(i,j) for i in range(8) for j in range(i+1,8)],
 'Q3':[(0,1),(1,2),(2,3),(3,0),(4,5),(5,6),(6,7),(7,4),(0,4),(1,5),(2,6),(3,7)],
 'K44':[(i,4+j) for i in range(4) for j in range(4)],
 'C8':[(i,(i+1)%8) for i in range(8)],
 'K4K4':[(i,j) for i in range(4) for j in range(i+1,4)]+[(i,j) for i in range(4,8) for j in range(i+1,8)],
}
for name,edges in graphs.items():
    torch.manual_seed(0)
    Hre=(torch.randn(4,4)*0.5).requires_grad_(True)
    Him=(torch.randn(4,4)*0.5).requires_grad_(True)
    opt=torch.optim.Adam([Hre,Him],lr=0.05)
    best=1e9
    for it in range(151):
        opt.zero_grad()
        H=Hre+1j*Him
        l=loss_of(H,edges)
        best=min(best,float(l.detach()))
        l.backward(); opt.step()
    print(name,'best',best,flush=True)
