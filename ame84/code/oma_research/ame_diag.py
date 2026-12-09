import numpy as np
from itertools import combinations
def gadd(a,b): return a^b
mul=[[0]*4 for _ in range(4)]
log={1:0,2:1,3:2}; pw={0:1,1:2,2:3}
for a in range(4):
    for b in range(4):
        mul[a][b]=0 if (a==0 or b==0) else pw[(log[a]+log[b])%3]
psi=np.zeros((4,)*4,dtype=complex)
for x in range(4):
    for y in range(4):
        psi[x,y,gadd(x,y),gadd(x,mul[2][y])]=0.25
psi8=np.kron(psi.reshape(-1),psi.reshape(-1)).reshape((4,)*8)
U=np.load('D:/lefttosolve/oma-research/ame8_Us_best2.npy')
def apply_pairs(state,Us,perm,inv):
    T=state.reshape((4,)*8)
    Tp=T.transpose(perm).reshape(16,16,16,16)
    for ax in range(4):
        Tp=np.moveaxis(Tp,ax,0)
        M=Us[ax]@Tp.reshape(16,-1)
        Tp=M.reshape((16,)*4)
        Tp=np.moveaxis(Tp,0,ax)
    return Tp.reshape((4,)*8).transpose(inv).reshape(-1)
s=apply_pairs(psi8,U,(0,4,1,5,2,6,3,7),(0,2,4,6,1,3,5,7))
print('norm',np.linalg.norm(s))
rows=[]
for S in combinations(range(8),4):
    comp=[i for i in range(8) if i not in S]
    T2=s.reshape((4,)*8).transpose(list(S)+comp).reshape(256,-1)
    rho=T2@T2.conj().T
    dev=float(np.linalg.norm(rho-np.eye(256)/256)**2)
    rows.append((dev,S))
rows.sort(reverse=True)
for dev,S in rows[:10]:
    print(f'{dev:.9f}  {S}')
print('sum',sum(d for d,_ in rows))
