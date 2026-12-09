import numpy as np, torch, itertools
from itertools import combinations
torch.set_default_dtype(torch.float64)
n=8; d=4
X=torch.tensor(list(itertools.product(range(d), repeat=n)),dtype=torch.long)
subsets=[]
for S in combinations(range(n),n//2):
    if tuple(sorted(set(range(n))-set(S))) not in subsets: subsets.append(S)
I=torch.eye(d**(n//2),dtype=torch.complex128)/d**(n//2)

def state(Hs,edges):
    vals=torch.ones(X.shape[0],dtype=torch.complex128)
    for k,(i,j) in enumerate(edges):
        vals=vals*Hs[k][X[:,i],X[:,j]]
    return vals/torch.linalg.norm(vals)

def loss_of(Hs,edges):
    s=state(Hs,edges).reshape((d,)*n); loss=0.0
    for S in subsets:
        comp=[i for i in range(n) if i not in S]
        T2=s.permute(list(S)+comp).reshape(d**(n//2),-1)
        rho=T2@T2.conj().transpose(0,1)
        loss=loss+torch.sum(torch.abs(rho-I)**2)
    return loss

graphs={
 'Q3':[(0,1),(1,2),(2,3),(3,0),(4,5),(5,6),(6,7),(7,4),(0,4),(1,5),(2,6),(3,7)],
 'K8':[(i,j) for i in range(8) for j in range(i+1,8)],
 'K44':[(i,4+j) for i in range(4) for j in range(4)],
}
for name,edges in graphs.items():
    torch.manual_seed(0)
    Hre=[(torch.randn(4,4)*0.4).requires_grad_(True) for _ in edges]
    Him=[(torch.randn(4,4)*0.4).requires_grad_(True) for _ in edges]
    opt=torch.optim.Adam(Hre+Him,lr=0.03)
    best=1e9
    for it in range(251):
        opt.zero_grad()
        Hs=[Hre[k]+1j*Him[k] for k in range(len(edges))]
        l=loss_of(Hs,edges)
        best=min(best,float(l.detach()))
        l.backward(); opt.step()
    print(name,'best',best,flush=True)
