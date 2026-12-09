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
U1=torch.tensor(np.load('D:/lefttosolve/oma-research/ame8_Us_best2.npy'),dtype=torch.complex128)

def apply_pairs(state,Us,perm,inv):
    T=state.reshape((4,)*8)
    Tp=T.permute(*perm).reshape(16,16,16,16)
    for ax in range(4):
        Tp=Tp.movedim(ax,0)
        M=Us[ax]@Tp.reshape(16,-1)
        Tp=M.reshape((16,)*4).movedim(0,ax)
    return Tp.reshape((4,)*8).permute(*inv).reshape(-1)

PERM1=(0,4,1,5,2,6,3,7); INV1=(0,2,4,6,1,3,5,7)
PERM2=(0,5,1,6,2,7,3,4); INV2=(0,2,4,6,7,1,3,5)

def state_after(Vs):
    s=apply_pairs(psi8,U1,PERM1,INV1)
    return apply_pairs(s,Vs,PERM2,INV2)

def loss_fn(Vs):
    p=state_after(Vs).reshape((4,)*8); loss=0.0
    for S in subsets:
        comp=[i for i in range(8) if i not in S]
        T2=p.permute(list(S)+comp).reshape(256,-1); rho=T2@T2.conj().transpose(0,1)
        loss=loss+torch.sum(torch.abs(rho-I)**2)
    return loss

torch.manual_seed(0)
Araw=[(torch.randn((16,16))*0.01).requires_grad_(True) for _ in range(4)]
Braw=[(torch.randn((16,16))*0.01).requires_grad_(True) for _ in range(4)]
opt=torch.optim.Adam(Araw+Braw,lr=0.01)
best=(1e9,None)
for it in range(501):
    opt.zero_grad()
    Vs=[]
    for i in range(4):
        A=(Araw[i]+Araw[i].T)/2; B=(Braw[i]-Braw[i].T)/2
        Vs.append(torch.linalg.matrix_exp(1j*(A+1j*B)))
    loss=loss_fn(Vs); l=float(loss.detach())
    if l<best[0]: best=(l,[v.detach().clone() for v in Vs])
    if it%50==0: print(it,l,flush=True)
    loss.backward(); opt.step()
print('best',best[0])
np.save('D:/lefttosolve/oma-research/ame8_layer2.npy',np.stack([v.numpy() for v in best[1]]))
