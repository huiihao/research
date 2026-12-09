import numpy as np, torch
from itertools import combinations
torch.set_default_dtype(torch.float64)
def gadd(a,b): return a^b
mul=[[0]*4 for _ in range(4)]
log={1:0,2:1,3:2}; pw={0:1,1:2,2:3}
for a in range(4):
    for b in range(4):
        mul[a][b]=0 if (a==0 or b==0) else pw[(log[a]+log[b])%3]
psi=np.zeros((4,)*4,dtype=np.complex128)
for x in range(4):
    for y in range(4):
        psi[x,y,gadd(x,y),gadd(x,mul[2][y])]=0.25
psi8=torch.tensor(np.kron(psi.reshape(-1),psi.reshape(-1)).reshape((4,)*8),dtype=torch.complex128)
subsets=[]
for S in combinations(range(8),4):
    if tuple(sorted(set(range(8))-set(S))) not in subsets: subsets.append(S)
I=torch.eye(256,dtype=torch.complex128)/256
def state_after(U):
    T=psi8.reshape((4,)*8); Tp=T.permute(3,4,0,1,2,5,6,7).reshape(16,-1)
    M=U@Tp; Tn=M.reshape((4,4,4,4,4,4,4,4))
    return Tn.permute(2,3,4,0,1,5,6,7).reshape(-1)
def loss_fn(U):
    p=state_after(U).reshape((4,)*8); loss=0.0
    for S in subsets:
        comp=[i for i in range(8) if i not in S]
        T2=p.permute(list(S)+comp).reshape(256,-1); rho=T2@T2.conj().transpose(0,1)
        loss=loss+torch.sum(torch.abs(rho-I)**2)
    return loss
best=(1e9,None)
for seed in range(3):
    torch.manual_seed(seed)
    Araw=(torch.randn((16,16))*0.3).requires_grad_(True)
    Braw=(torch.randn((16,16))*0.3).requires_grad_(True)
    opt=torch.optim.Adam([Araw,Braw],lr=0.03)
    for it in range(151):
        opt.zero_grad()
        A=(Araw+Araw.T)/2; B=(Braw-Braw.T)/2
        U=torch.linalg.matrix_exp(1j*(A+1j*B))
        loss=loss_fn(U)
        if it%30==0: print('seed',seed,'it',it,'loss',float(loss.detach()),flush=True)
        loss.backward(); opt.step()
    A=(Araw+Araw.T)/2; B=(Braw-Braw.T)/2; U=torch.linalg.matrix_exp(1j*(A+1j*B)).detach()
    l=float(loss_fn(U).detach())
    print('seed',seed,'final',l,flush=True)
    if l<best[0]: best=(l,U)
print('best',best[0])
if best[1] is not None:
    np.save('D:/lefttosolve/oma-research/ame8_U_best.npy',best[1].numpy())
