import numpy as np, torch, itertools
from itertools import combinations
torch.set_default_dtype(torch.float64)
n=8; d=4
X=torch.tensor(list(itertools.product(range(d), repeat=n)),dtype=torch.float64)  # (65536,8) values 0..3
subsets=[]
for S in combinations(range(n),n//2):
    if tuple(sorted(set(range(n))-set(S))) not in subsets: subsets.append(S)
I=torch.eye(d**(n//2),dtype=torch.complex128)/d**(n//2)
singles=list(range(n)); pairs=[(i,j) for i in range(n) for j in range(i+1,n)]
triples=[(i,j,k) for i in range(n) for j in range(i+1,n) for k in range(j+1,n)]
print('terms',len(singles),len(pairs),len(triples),flush=True)

def theta(par):
    a=par[:n]; b=par[n:n+len(pairs)]; c=par[n+len(pairs):]
    th=X[:,0]*a[0]
    for i in range(1,n): th=th+X[:,i]*a[i]
    for idx,(i,j) in enumerate(pairs): th=th+b[idx]*X[:,i]*X[:,j]
    for idx,(i,j,k) in enumerate(triples): th=th+c[idx]*X[:,i]*X[:,j]*X[:,k]
    return th

def state(par):
    return torch.exp(1j*theta(par))/256.0

def loss_of(par):
    s=state(par).reshape((d,)*n); loss=0.0
    for S in subsets:
        comp=[i for i in range(n) if i not in S]
        T2=s.permute(list(S)+comp).reshape(d**(n//2),-1)
        rho=T2@T2.conj().transpose(0,1)
        loss=loss+torch.sum(torch.abs(rho-I)**2)
    return loss

torch.manual_seed(0)
par=(torch.randn(n+len(pairs)+len(triples))*3.0).requires_grad_(True)
opt=torch.optim.Adam([par],lr=0.05)
best=1e9
for it in range(501):
    opt.zero_grad()
    l=loss_of(par)
    best=min(best,float(l.detach()))
    if it%50==0: print(it,float(l.detach()),flush=True)
    l.backward(); opt.step()
print('best',best)
np.save('D:/lefttosolve/oma-research/polyphase.npy',par.detach().numpy())
