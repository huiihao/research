import numpy as np, torch, itertools
from itertools import combinations
torch.set_default_dtype(torch.float64)
n=8; d=4
X=torch.tensor(list(itertools.product(range(d), repeat=n)),dtype=torch.long)
subsets=[]
for S in combinations(range(n),n//2):
    if tuple(sorted(set(range(n))-set(S))) not in subsets: subsets.append(S)
I=torch.eye(d**(n//2),dtype=torch.complex128)/d**(n//2)

def state(phis,edges):
    vals=torch.ones(X.shape[0],dtype=torch.complex128)
    for k,(i,j) in enumerate(edges):
        vals=vals*torch.exp(1j*phis[k][X[:,i],X[:,j]])
    return vals/256.0

def loss_of(phis,edges):
    s=state(phis,edges).reshape((d,)*n); loss=0.0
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
 'C8':[(i,(i+1)%8) for i in range(8)],
}
for name,edges in graphs.items():
    torch.manual_seed(0)
    phis=[(torch.randn(4,4)*3.0).requires_grad_(True) for _ in edges]
    opt=torch.optim.Adam(phis,lr=0.05)
    best=1e9
    for it in range(401):
        opt.zero_grad()
        l=loss_of(phis,edges)
        best=min(best,float(l.detach()))
        l.backward(); opt.step()
    print(name,'best',best,flush=True)
    np.save(f'D:/lefttosolve/oma-research/phase_{name}.npy',np.stack([p.detach().numpy() for p in phis]))
