import numpy as np
from itertools import combinations

def ame44():
    def gadd(a,b): return a^b
    mul=[[0]*4 for _ in range(4)]; log={1:0,2:1,3:2}; pw={0:1,1:2,2:3}
    for a in range(4):
        for b in range(4):
            mul[a][b]=0 if (a==0 or b==0) else pw[(log[a]+log[b])%3]
    psi=np.zeros((4,)*4,dtype=complex)
    for x in range(4):
        for y in range(4):
            psi[x,y,gadd(x,y),gadd(x,mul[2][y])]=0.25
    return psi

def apply_gate(T,p,q,g):
    T=np.moveaxis(T,[p,q],[0,1]); shp=T.shape
    T=(g@T.reshape(16,-1)).reshape(shp)
    return np.moveaxis(T,[0,1],[p,q])

z=np.load('D:/lefttosolve/paper/ancillary/near_solution_gates.npz')
gates=z['gates']; pairs=z['party_pairs']
print('stored loss',float(z['loss']),'failing',z['failing_cut'])
T=np.kron(ame44().reshape(-1),ame44().reshape(-1)).reshape((4,)*8).astype(complex)
for g,(p,q) in zip(gates,pairs):
    T=apply_gate(T,int(p),int(q),g)
print('norm',np.linalg.norm(T))
subs=[]
for S in combinations(range(8),4):
    if tuple(sorted(set(range(8))-set(S))) not in subs: subs.append(S)
I=np.eye(256)/256
tot=0.0; ds=[]
for S in subs:
    cc=[k for k in range(8) if k not in S]
    M=np.transpose(T,list(S)+cc).reshape(256,256)
    rho=M@M.conj().T
    d=np.linalg.norm(rho-I)**2; tot+=d; ds.append((d,S))
ds.sort(reverse=True)
print('total loss',tot,'(x256=%.6f)'%(tot*256))
for d,S in ds[:5]: print('  cut',S,'dev %.3e (x256 %.4f)'%(d,d*256))
S=ds[0][1]; cc=[k for k in range(8) if k not in S]
M=np.transpose(T,list(S)+cc).reshape(256,256)
sv=np.linalg.svd(M,compute_uv=False)
print('sv max %.6f min %.3e'%(sv.max(),sv.min()))
print('count sv>1e-3',int((sv>1e-3).sum()),'between 1e-12 and 1e-6',int(((sv>1e-12)&(sv<1e-6)).sum()),'below1e-12',int((sv<=1e-12).sum()))
np.save('D:/lefttosolve/agents/tensor_code/near_state.npy', T)
