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
def apply_gate(state,U,p,q):
    T=state.reshape((4,)*8); others=[i for i in range(8) if i not in (p,q)]
    perm=tuple([p,q]+others); inv=tuple(np.argsort(perm))
    M=U@T.permute(*perm).reshape(16,-1)
    return M.reshape((4,4)+(4,)*6).permute(*inv).reshape(-1)
def loss_of(pairs,Us):
    s=psi8
    for (p,q),U in zip(pairs,Us): s=apply_gate(s,U,p,q)
    p8=s.reshape((4,)*8); loss=0.0
    for S in subsets:
        comp=[i for i in range(8) if i not in S]
        T2=p8.permute(list(S)+comp).reshape(256,-1); rho=T2@T2.conj().transpose(0,1)
        loss=loss+torch.sum(torch.abs(rho-I)**2)
    return loss
matchings={'sh1':[(0,5),(1,6),(2,7),(3,4)],'sh2':[(0,6),(1,7),(2,4),(3,5)],'sh3':[(0,7),(1,4),(2,5),(3,6)]}
for name,pairs in matchings.items():
    torch.manual_seed(0)
    # stage 1: shared gate
    A=(torch.randn((16,16))*0.03).requires_grad_(True); B=(torch.randn((16,16))*0.03).requires_grad_(True)
    opt=torch.optim.Adam([A,B],lr=0.02)
    for it in range(151):
        opt.zero_grad(); As=(A+A.T)/2; Bs=(B-B.T)/2
        U=torch.linalg.matrix_exp(1j*(As+1j*Bs))
        l=loss_of(pairs,[U]*4); l.backward(); opt.step()
    As=(A+A.T)/2; Bs=(B-B.T)/2; U0=torch.linalg.matrix_exp(1j*(As+1j*Bs)).detach()
    l1=float(loss_of(pairs,[U0]*4).detach()); print(name,'stage1',l1,flush=True)
    # stage 2: independent gates near U0
    Ar=[(torch.randn((16,16))*0.01).requires_grad_(True) for _ in range(4)]
    Br=[(torch.randn((16,16))*0.01).requires_grad_(True) for _ in range(4)]
    opt=torch.optim.Adam(Ar+Br,lr=0.005); best=l1
    for it in range(251):
        opt.zero_grad(); Us=[]
        for i in range(4):
            Ai=(Ar[i]+Ar[i].T)/2; Bi=(Br[i]-Br[i].T)/2
            Us.append(U0@torch.linalg.matrix_exp(1j*(Ai+1j*Bi)))
        l=loss_of(pairs,Us); best=min(best,float(l.detach())); l.backward(); opt.step()
    print(name,'best',best,flush=True)
