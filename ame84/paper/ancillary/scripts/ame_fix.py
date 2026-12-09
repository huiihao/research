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
    Tp=state.reshape((4,)*8).permute(*perm).reshape(16,16,16,16)
    for ax in range(4):
        Tp=Tp.movedim(ax,0); M=Us[ax]@Tp.reshape(16,-1)
        Tp=M.reshape((16,)*4).movedim(0,ax)
    return Tp.reshape((4,)*8).permute(*inv).reshape(-1)

def apply_gate(state,U,p,q):
    T=state.reshape((4,)*8)
    others=[i for i in range(8) if i not in (p,q)]
    perm=tuple([p,q]+others); inv=tuple(np.argsort(perm))
    T2=T.permute(*perm).reshape(16,-1)
    M=U@T2
    return M.reshape((4,4)+(4,)*6).permute(*inv).reshape(-1)

def base_state():
    return apply_pairs(psi8,U1,(0,4,1,5,2,6,3,7),(0,2,4,6,1,3,5,7))

def loss_of(p,q,W):
    s=apply_gate(base_state(),W,p,q)
    p8=s.reshape((4,)*8); loss=0.0
    for S in subsets:
        comp=[i for i in range(8) if i not in S]
        T2=p8.permute(list(S)+comp).reshape(256,-1); rho=T2@T2.conj().transpose(0,1)
        loss=loss+torch.sum(torch.abs(rho-I)**2)
    return loss

print('base loss',float(loss_of(0,1,torch.eye(16,dtype=torch.complex128))),flush=True)
pairs=[(2,4),(0,1),(3,6),(4,5),(0,7),(1,2)]
best=(1e9,None,None)
for (p,q) in pairs:
    torch.manual_seed(0)
    Araw=(torch.randn((16,16))*0.02).requires_grad_(True)
    Braw=(torch.randn((16,16))*0.02).requires_grad_(True)
    opt=torch.optim.Adam([Araw,Braw],lr=0.01)
    for it in range(101):
        opt.zero_grad()
        A=(Araw+Araw.T)/2; B=(Braw-Braw.T)/2
        W=torch.linalg.matrix_exp(1j*(A+1j*B))
        l=loss_of(p,q,W)
        l.backward(); opt.step()
    A=(Araw+Araw.T)/2; B=(Braw-Braw.T)/2
    W=torch.linalg.matrix_exp(1j*(A+1j*B))
    l=float(loss_of(p,q,W).detach())
    print('pair',(p,q),'loss',l,flush=True)
    if l<best[0]: best=(l,p,q,W.detach())
print('best',best[0],best[1],best[2])
np.save('D:/lefttosolve/oma-research/ame8_extra_gate.npy',best[3].numpy())
