import numpy as np, torch
from itertools import combinations

torch.set_default_dtype(torch.float64)
# GF(4)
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
psi8=torch.tensor(np.kron(psi.reshape(-1),psi.reshape(-1)).reshape((4,)*8), dtype=torch.complex128)

# P gate: permutation from bipartition (0,1)|(2,3)
P=np.zeros((16,16),dtype=np.complex128)
for x in range(4):
    for y in range(4):
        co=[x,y,gadd(x,y),gadd(x,mul[2][y])]
        P[co[0]*4+co[1], co[2]*4+co[3]]=1
P=torch.tensor(P,dtype=torch.complex128)

subsets=[]
for S in combinations(range(8),4):
    if tuple(sorted(set(range(8))-set(S))) not in subsets:
        subsets.append(S)
print('subsets',len(subsets))

I=torch.eye(256,dtype=torch.complex128)/256

def state_after(U):
    T=psi8.reshape((4,)*8)
    Tp=T.permute(3,4,0,1,2,5,6,7).reshape(16,-1)
    M=U@Tp
    Tn=M.reshape((4,4,4,4,4,4,4,4))
    return Tn.permute(2,3,4,0,1,5,6,7).reshape(-1)

def loss_fn(U):
    psi_new=state_after(U).reshape((4,)*8)
    loss=0.0
    for S in subsets:
        comp=[i for i in range(8) if i not in S]
        T2=psi_new.permute(list(S)+comp).reshape(256,-1)
        rho=T2@T2.conj().transpose(0,1)
        d=rho-I
        loss=loss+torch.sum(torch.abs(d)**2)
    return loss

# parameters: U = P @ expm(1j H), H = A + iB, A symmetric, B antisymmetric
Araw=torch.zeros((16,16),requires_grad=True)
Braw=torch.zeros((16,16),requires_grad=True)
opt=torch.optim.Adam([Araw,Braw], lr=0.02)

def getU():
    A=(Araw+Araw.T)/2
    B=(Braw-Braw.T)/2
    H=A+1j*B
    U=P@torch.linalg.matrix_exp(1j*H)
    return U

for it in range(201):
    opt.zero_grad()
    U=getU()
    loss=loss_fn(U)
    if it%20==0:
        print(it, float(loss.detach()), flush=True)
    loss.backward()
    opt.step()
U=getU().detach()
print('final loss', float(loss_fn(U).detach()))
np.save('D:/lefttosolve/oma-research/ame8_U.npy', U.numpy())
