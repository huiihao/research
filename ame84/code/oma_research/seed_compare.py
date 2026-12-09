"""Compare the wrong GF(4)-multiplication seed vs the correct AME(4,4) seed
for the two-block eight-ququart construction, with the saved gates and with
identity gates.  The final state is always evaluated by its 35 cut losses."""
import numpy as np, itertools
from itertools import combinations

def build_subs():
    subs=[]
    for S in combinations(range(8),4):
        if tuple(sorted(set(range(8))-set(S))) not in subs: subs.append(S)
    return subs
subs=build_subs()
I=np.eye(256)/256

def state4(kind):
    psi=np.zeros((4,)*4,dtype=complex)
    if kind=='multable':
        mul=[[0,0,0,0],[0,1,2,3],[0,2,3,1],[0,3,1,2]]
        for x in range(4):
            for y in range(4):
                psi[x,y,x^y,x^mul[2][y]]=0.25
    elif kind=='ame44':
        mula=[0,2,3,1]
        for x in range(4):
            for y in range(4):
                psi[x,y,x^y,x^mula[y]]=0.25
    return psi

def build8(kind,U):
    psi=state4(kind)
    psi8=np.kron(psi.reshape(-1),psi.reshape(-1)).reshape((4,)*8)
    T=psi8.transpose((0,4,1,5,2,6,3,7)).reshape(16,16,16,16)
    for ax in range(4):
        T=np.moveaxis(T,ax,0); T=U[ax]@T.reshape(16,-1); T=T.reshape((16,)*4); T=np.moveaxis(T,0,ax)
    return T.reshape((4,)*8).transpose((0,2,4,6,1,3,5,7))

def devs(T):
    out=[]
    for S in subs:
        comp=[k for k in range(8) if k not in S]
        M=T.transpose(list(S)+comp).reshape(256,256)
        rho=M@M.conj().T
        out.append(float(np.linalg.norm(rho-I)**2))
    return np.array(out)

Us=np.load('D:/lefttosolve/oma-research/ame8_Us_best2.npy')
Uid=[np.eye(16,dtype=complex)]*4
print('saved gates shape',Us.shape)
for kind in ['multable','ame44']:
    for name,U in [('identity',Uid),('saved',Us)]:
        T=build8(kind,U)
        d=devs(T)
        good=int((d<1e-10).sum())
        print(f'{kind:8s} {name:8s}: good {good}/35, total {d.sum():.6f} = {d.sum()*256:.3f}/256, max {d.max():.4e}')
