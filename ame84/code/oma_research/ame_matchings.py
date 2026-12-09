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
    T=state.reshape((4,)*8)
    others=[i for i in range(8) if i not in (p,q)]
    perm=tuple([p,q]+others); inv=tuple(np.argsort(perm))
    M=U@T.permute(*perm).reshape(16,-1)
    return M.reshape((4,4)+(4,)*6).permute(*inv).reshape(-1)

def loss_of(pairs,Us):
    s=psi8
    for (p,q),U in zip(pairs,Us):
        s=apply_gate(s,U,p,q)
    p8=s.reshape((4,)*8); loss=0.0
    for S in subsets:
        comp=[i for i in range(8) if i not in S]
        T2=p8.permute(list(S)+comp).reshape(256,-1); rho=T2@T2.conj().transpose(0,1)
        loss=loss+torch.sum(torch.abs(rho-I)**2)
    return loss

matchings={
 'id':   [(0,4),(1,5),(2,6),(3,7)],
 'sh1':  [(0,5),(1,6),(2,7),(3,4)],
 'sh2':  [(0,6),(1,7),(2,4),(3,5)],
 'sh3':  [(0,7),(1,4),(2,5),(3,6)],
}
for name,pairs in matchings.items():
    torch.manual_seed(0)
    Araw=[(torch.randn((16,16))*0.03).requires_grad_(True) for _ in range(4)]
    Braw=[(torch.randn((16,16))*0.03).requires_grad_(True) for _ in range(4)]
    opt=torch.optim.Adam(Araw+Braw,lr=0.02)
    best=1e9
    for it in range(201):
        opt.zero_grad()
        Us=[]
        for i in range(4):
            A=(Araw[i]+Araw[i].T)/2; B=(Braw[i]-Braw[i].T)/2
            Us.append(torch.linalg.matrix_exp(1j*(A+1j*B)))
        l=loss_of(pairs,Us)
        best=min(best,float(l.detach()))
        l.backward(); opt.step()
    print(name,'best',best,flush=True)
